from __future__ import annotations

import unittest
from unittest.mock import patch

import api.app as api_app
from fastapi import Response
from mysetup.arduino_bridge import ArduinoBridge


class RoutedHandRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        with api_app.state.lock:
            api_app.state.discovery_profile_cache.clear()
            api_app.state.routed_port_baud_cache.clear()

    def test_resolve_hand_ids_keeps_config_when_overlap_exists(self) -> None:
        bridge = ArduinoBridge(transport="serial", target="/dev/cu.fake", simulation=False)
        with api_app.state.lock:
            with patch("api.app._get_arduino_bridge_locked", return_value=bridge):
                with patch(
                    "api.app._probe_serial_ids_for_discovery_locked",
                    return_value={"detectedIds": [9, 10, 11, 12, 13, 14, 15, 16]},
                ):
                    ids, source = api_app._resolve_hand_ids_for_route_locked(
                        hand="left",
                        route_port="/dev/cu.route",
                    )

        self.assertEqual(source, "configured")
        self.assertEqual(ids, [9, 10, 11, 12, 13, 14, 15, 16])

    def test_resolve_hand_ids_remaps_when_no_overlap(self) -> None:
        bridge = ArduinoBridge(transport="serial", target="/dev/cu.fake", simulation=False)
        with api_app.state.lock:
            with patch("api.app._get_arduino_bridge_locked", return_value=bridge):
                with patch(
                    "api.app._probe_serial_ids_for_discovery_locked",
                    return_value={"detectedIds": [1, 2, 3, 4, 5, 6, 7, 8]},
                ):
                    ids, source = api_app._resolve_hand_ids_for_route_locked(
                        hand="left",
                        route_port="/dev/cu.route",
                    )

        self.assertEqual(source, "detected")
        self.assertEqual(ids, [1, 2, 3, 4, 5, 6, 7, 8])

    def test_probe_serial_ids_uses_baud_fallback_and_caches_result(self) -> None:
        bridge = ArduinoBridge(transport="serial", target="/dev/cu.fake", simulation=False)
        target = "/dev/cu.route"

        class FakeController:
            def __init__(self, baudrate: int) -> None:
                self.baudrate = int(baudrate)

            def ping(self, motor_id: int) -> bool:
                if self.baudrate != 115_200:
                    return False
                return int(motor_id) in {1, 2}

            def scan_ids(self, min_id: int = 1, max_id: int = 30, per_id_sleep: float = 0.0) -> list[int]:
                _ = min_id
                _ = max_id
                _ = per_id_sleep
                return []

        def fake_connect(*, port: str, baudrate: int, timeout: float):
            _ = timeout
            self.assertEqual(port, target)
            return FakeController(baudrate=baudrate)

        with api_app.state.lock:
            with patch("api.app._probe_baud_candidates_for_port_locked", return_value=[1_000_000, 115_200]):
                with patch("api.app._routed_controller_or_connect_locked", side_effect=fake_connect):
                    payload = api_app._probe_serial_ids_for_discovery_locked(port=target, bridge=bridge)

            key = api_app._serial_port_key(target)
            self.assertEqual(payload.get("detectedIds"), [1, 2])
            self.assertEqual(int(payload.get("baudrate", 0)), 115_200)
            self.assertEqual(int(api_app.state.routed_port_baud_cache.get(key, 0)), 115_200)

    def test_devices_topology_fallback_rebalances_duplicate_left_profiles(self) -> None:
        bridge = ArduinoBridge(transport="serial", target="/dev/cu.usbA", simulation=False)
        fake_devices = [
            {
                "id": "esp32-a",
                "label": "ESP32 A",
                "portPath": "/dev/cu.usbA",
                "target": "/dev/cu.usbA",
                "connected": True,
                "simulation": False,
                "handProfile": "left",
                "handProfileSource": "device",
                "motorCount": 1,
                "role": "active_bridge",
                "transport": "serial",
            },
            {
                "id": "esp32-b",
                "label": "ESP32 B",
                "portPath": "/dev/cu.usbB",
                "target": "/dev/cu.usbB",
                "connected": True,
                "simulation": False,
                "handProfile": "left",
                "handProfileSource": "device",
                "motorCount": 1,
                "role": "detected_port",
                "transport": "serial",
            },
        ]

        with patch("api.app._get_arduino_bridge_locked", return_value=bridge):
            with patch("api.app._build_wifi_discovery_targets_locked", return_value=[]):
                with patch("api.app._controller_for_serial_port_locked", return_value=None):
                    with patch("api.app.discover_esp32_devices", return_value=(fake_devices, None)):
                        payload = api_app.get_arduino_devices(Response())

        summary = payload.get("summary", {})
        self.assertEqual(int(summary.get("leftHands", 0)), 1)
        self.assertEqual(int(summary.get("rightHands", 0)), 1)
        data = payload.get("data", [])
        self.assertEqual(len(data), 2)
        inferred = next((item for item in data if item.get("id") == "esp32-b"), None)
        self.assertIsNotNone(inferred)
        self.assertEqual(str((inferred or {}).get("handProfile")), "right")
        self.assertTrue(bool((inferred or {}).get("inferredFromTopology")))

    def test_devices_topology_fallback_uses_serial_pair_even_with_extra_tcp(self) -> None:
        bridge = ArduinoBridge(transport="serial", target="/dev/cu.usbA", simulation=False)
        fake_devices = [
            {
                "id": "esp32-a",
                "label": "ESP32 A",
                "portPath": "/dev/cu.usbA",
                "target": "/dev/cu.usbA",
                "connected": True,
                "simulation": False,
                "handProfile": "left",
                "handProfileSource": "device",
                "motorCount": 1,
                "role": "active_bridge",
                "transport": "serial",
            },
            {
                "id": "esp32-b",
                "label": "ESP32 B",
                "portPath": "/dev/cu.usbB",
                "target": "/dev/cu.usbB",
                "connected": True,
                "simulation": False,
                "handProfile": "left",
                "handProfileSource": "device",
                "motorCount": 1,
                "role": "detected_port",
                "transport": "serial",
            },
            {
                "id": "tcp:esp32.local:7777",
                "label": "ESP32 Wi-Fi (esp32.local:7777)",
                "portPath": "esp32.local:7777",
                "target": "esp32.local:7777",
                "connected": True,
                "simulation": False,
                "handProfile": "unknown",
                "handProfileSource": "unknown",
                "motorCount": None,
                "role": "detected_port",
                "transport": "tcp",
            },
        ]

        with patch("api.app._get_arduino_bridge_locked", return_value=bridge):
            with patch("api.app._build_wifi_discovery_targets_locked", return_value=[]):
                with patch("api.app._controller_for_serial_port_locked", return_value=None):
                    with patch("api.app.discover_esp32_devices", return_value=(fake_devices, None)):
                        payload = api_app.get_arduino_devices(Response())

        summary = payload.get("summary", {})
        self.assertEqual(int(summary.get("leftHands", 0)), 1)
        self.assertEqual(int(summary.get("rightHands", 0)), 1)
        data = payload.get("data", [])
        inferred = next((item for item in data if item.get("id") == "esp32-b"), None)
        self.assertIsNotNone(inferred)
        self.assertEqual(str((inferred or {}).get("handProfile")), "right")


if __name__ == "__main__":
    unittest.main()
