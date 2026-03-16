from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app, state
from mysetup.motor_mapping import hand_targets_from_states, pair_targets_from_state


class MotorMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = {
            "safety": {
                "open_angle_deg": 35,
                "close_angle_deg": 90,
                "max_speed": 5,
            },
            "hands": {
                "right": {
                    "ids": [1, 2, 3, 4, 5, 6, 7, 8],
                    "middle_pos_deg": [0, 0, 0, 0, 0, 0, 0, 0],
                    "motor_direction": [1, 1, 1, 1, 1, 1, 1, 1],
                },
                "left": {
                    "ids": [11, 12, 13, 14, 15, 16, 17, 18],
                    "middle_pos_deg": [0, 0, 0, 0, 0, 0, 0, 0],
                    "motor_direction": [1, 1, 1, 1, 1, 1, 1, 1],
                },
            },
        }
        with state.lock:
            self._original_config = state.config
            state.config = self._config
        self.client = TestClient(app)

    def tearDown(self) -> None:
        with state.lock:
            state.config = self._original_config

    def test_left_non_thumb_pairs_are_inverted_but_thumb_is_not(self) -> None:
        right_open = pair_targets_from_state(self._config, "right", 0, "open")
        left_open = pair_targets_from_state(self._config, "left", 0, "open")
        left_thumb_open = pair_targets_from_state(self._config, "left", 3, "open")

        self.assertEqual(right_open["command_deg"], [-35.0, 35.0])
        self.assertEqual(left_open["command_deg"], [35.0, -35.0])
        self.assertEqual(left_thumb_open["command_deg"], [-35.0, 35.0])

    def test_hand_targets_return_eight_motor_targets(self) -> None:
        mapping = hand_targets_from_states(self._config, "left", ["open", "middle", "close", "close"])

        self.assertEqual(mapping["states"], ["open", "middle", "close", "close"])
        self.assertEqual(mapping["ids"], [11, 12, 13, 14, 15, 16, 17, 18])
        self.assertEqual(mapping["command_deg"], [35.0, -35.0, 0.0, -0.0, -90.0, 90.0, 90.0, -90.0])
        self.assertEqual(mapping["target_deg"], [35.0, -35.0, 0.0, -0.0, -90.0, 90.0, 90.0, -90.0])

    def test_targets_endpoint_exposes_simple_mapping(self) -> None:
        res = self.client.post(
            "/api/hands/left/targets-from-states",
            json={"states": ["open", "middle", "close", "open"]},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["states"], ["open", "middle", "close", "open"])
        self.assertEqual(payload["ids"], [11, 12, 13, 14, 15, 16, 17, 18])
        self.assertEqual(payload["target_deg"], [35.0, -35.0, 0.0, -0.0, -90.0, 90.0, -35.0, 35.0])

    def test_motor_inference_accepts_cross_hand_model_with_explicit_remap(self) -> None:
        session = {
            "session_id": "left-session",
            "hand": "left",
            "summary": {
                "candidates": [
                    {
                        "status": "done",
                        "model_name": "mlp",
                        "label": "MLP PyTorch",
                        "artifact_path": "models/fake.pt",
                    }
                ]
            },
        }
        left_targets = hand_targets_from_states(
            self._config,
            "left",
            ["open", "middle", "close", "open"],
        )["target_deg"]
        right_targets = hand_targets_from_states(
            self._config,
            "right",
            ["open", "middle", "close", "open"],
        )["target_deg"]

        with patch("api.app._find_motor_training_session", return_value=session), patch(
            "api.app._load_motor_model_artifact_cached",
            return_value=({"kind": "mlp", "feature_count": 63}, True),
        ), patch(
            "api.app._predict_motor_targets_from_model_payload",
            return_value={
                "kind": "mlp",
                "feature_count": 63,
                "motor_targets_deg": left_targets,
                "trace": None,
            },
        ):
            res = self.client.post(
                "/api/ml/motor-infer",
                json={
                    "hand": "right",
                    "session_id": "left-session",
                    "model_name": "mlp",
                    "features": [0.0] * 63,
                },
            )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["source_hand"], "left")
        self.assertTrue(payload["cross_hand_remap"])
        self.assertTrue(payload["feature_space_remap"])
        self.assertEqual(payload["model_kind"], "mlp")
        self.assertEqual(payload["motor_targets_deg"], right_targets)


if __name__ == "__main__":
    unittest.main()
