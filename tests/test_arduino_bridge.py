from __future__ import annotations

import unittest
from unittest.mock import patch

from mysetup.arduino_bridge import (
    ArduinoBridge,
    SerialCandidate,
    discover_esp32_devices,
    parse_hand_status_text,
)


class ArduinoBridgeParsingTests(unittest.TestCase):
    def test_parse_ok_hand_both(self) -> None:
        parsed = parse_hand_status_text("OK HAND BOTH")
        self.assertEqual(parsed.hand_profile, "both")
        self.assertEqual(parsed.hand_profile_source, "device")

    def test_parse_hand_right_with_ids_1_16_infers_both(self) -> None:
        payload = "\n".join(
            [
                "Connected",
                "Hand: right",
                "IDs: 1..16",
            ]
        )
        parsed = parse_hand_status_text(payload)
        self.assertEqual(parsed.hand_profile, "both")
        self.assertEqual(parsed.inferred_profile_from_ids, "both")

    def test_parse_multiline_probe_ids_infers_both(self) -> None:
        payload = "\n".join(
            [
                "Connected",
                "Hand: right",
                "/dev/cu.usbmodem1101",
                "USB-UART bridge",
                "Probe IDs",
                "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16",
            ]
        )
        parsed = parse_hand_status_text(payload)
        self.assertEqual(parsed.hand_profile, "both")
        self.assertEqual(parsed.explicit_profile, "right")
        self.assertEqual(parsed.inferred_profile_from_ids, "both")

    def test_prefer_configured_profile_keeps_both(self) -> None:
        payload = "Connected\nHand: right\nOK HAND RIGHT"
        parsed = parse_hand_status_text(
            payload,
            configured_profile="both",
            prefer_configured_profile=True,
        )
        self.assertEqual(parsed.hand_profile, "both")
        self.assertEqual(parsed.hand_profile_source, "configured")


class ArduinoBridgeSimulationTests(unittest.TestCase):
    def test_simulation_servo_left_right_both(self) -> None:
        bridge = ArduinoBridge(
            transport="serial",
            target="SIM",
            simulation=True,
            configured_hand_profile="both",
            prefer_configured_hand_profile=False,
        )

        left = bridge.execute_action(action="servo", hand="left", angle=35.0)
        right = bridge.execute_action(action="servo", hand="right", angle=125.0)
        both = bridge.execute_action(action="servo", hand="both", angle=80.0)
        status = bridge.execute_action(action="hand_status")

        self.assertTrue(left["ok"])
        self.assertTrue(right["ok"])
        self.assertTrue(both["ok"])
        self.assertEqual(status["handProfile"], "both")


class ArduinoBridgeDiscoveryTests(unittest.TestCase):
    def test_discovery_dedups_cu_tty_alias(self) -> None:
        active = ArduinoBridge(
            transport="serial",
            target="/dev/cu.usbmodemACTIVE",
            simulation=False,
            configured_hand_profile="left",
        )

        candidates = [
            SerialCandidate(
                path="/dev/cu.usbmodemSECOND",
                label="ESP32 USB (cu)",
                manufacturer="Espressif",
                description="USB Serial",
                product="ESP32",
                vendor_id=0x303A,
            ),
            SerialCandidate(
                path="/dev/tty.usbmodemSECOND",
                label="ESP32 USB (tty)",
                manufacturer="Espressif",
                description="USB Serial",
                product="ESP32",
                vendor_id=0x303A,
            ),
        ]

        def fake_refresh(
            self: ArduinoBridge,
            *,
            timeout_s: float | None = None,
            retry_no_data: bool = True,
            fallback_whoami: bool = True,
        ) -> dict[str, object]:
            _ = timeout_s
            _ = retry_no_data
            _ = fallback_whoami
            if self.target.endswith("ACTIVE"):
                return {
                    "connected": True,
                    "simulation": False,
                    "transport": "serial",
                    "target": self.target,
                    "handProfile": "left",
                    "handProfileSource": "device",
                    "motorCount": 1,
                }
            return {
                "connected": True,
                "simulation": False,
                "transport": "serial",
                "target": self.target,
                "handProfile": "right",
                "handProfileSource": "device",
                "motorCount": 1,
            }

        with patch("mysetup.arduino_bridge._candidate_from_list_ports", return_value=(candidates, None)):
            with patch("mysetup.arduino_bridge._candidate_from_dev_scan", return_value=[]):
                with patch.object(ArduinoBridge, "refresh_hand_profile", new=fake_refresh):
                    devices, warning = discover_esp32_devices(
                        active_bridge=active,
                        discovery_timeout_ms=350,
                        skip_active_bridge_refresh=False,
                    )

        self.assertIsNone(warning)
        self.assertEqual(len(devices), 2)
        detected = [d for d in devices if d["role"] == "detected_port"]
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0]["portPath"], "/dev/cu.usbmodemSECOND")

    def test_send_command_marks_connected_when_transport_reachable(self) -> None:
        bridge = ArduinoBridge(
            transport="serial",
            target="/dev/cu.fake",
            simulation=False,
        )

        with patch.object(ArduinoBridge, "_serial_command", return_value=""):
            response = bridge.send_command("HAND STATUS", retry_no_data=True)

        self.assertEqual(response, "")
        self.assertTrue(bool(bridge.status().get("connected")))

    def test_discovery_skips_busy_serial_port_probe(self) -> None:
        active = ArduinoBridge(
            transport="serial",
            target="/dev/cu.usbmodemACTIVE",
            simulation=False,
            configured_hand_profile="left",
        )

        candidates = [
            SerialCandidate(
                path="/dev/cu.usbmodemSECOND",
                label="ESP32 USB (cu)",
                manufacturer="Espressif",
                description="USB Serial",
                product="ESP32",
                vendor_id=0x303A,
            ),
        ]
        probed_targets: list[str] = []

        def fake_refresh(
            self: ArduinoBridge,
            *,
            timeout_s: float | None = None,
            retry_no_data: bool = True,
            fallback_whoami: bool = True,
        ) -> dict[str, object]:
            _ = timeout_s
            _ = retry_no_data
            _ = fallback_whoami
            target = str(self.target or "")
            probed_targets.append(target)
            if target.endswith("ACTIVE"):
                return {
                    "connected": True,
                    "simulation": False,
                    "transport": "serial",
                    "target": target,
                    "handProfile": "left",
                    "handProfileSource": "device",
                    "motorCount": 1,
                }
            return {
                "connected": True,
                "simulation": False,
                "transport": "serial",
                "target": target,
                "handProfile": "right",
                "handProfileSource": "device",
                "motorCount": 1,
            }

        with patch("mysetup.arduino_bridge._candidate_from_list_ports", return_value=(candidates, None)):
            with patch("mysetup.arduino_bridge._candidate_from_dev_scan", return_value=[]):
                with patch.object(ArduinoBridge, "refresh_hand_profile", new=fake_refresh):
                    devices, warning = discover_esp32_devices(
                        active_bridge=active,
                        discovery_timeout_ms=350,
                        skip_active_bridge_refresh=False,
                        busy_serial_targets={"/dev/cu.usbmodemSECOND"},
                    )

        self.assertIsNone(warning)
        self.assertEqual(len(devices), 2)
        detected = [d for d in devices if d["role"] == "detected_port"]
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0]["portPath"], "/dev/cu.usbmodemSECOND")
        self.assertTrue(bool(detected[0]["connected"]))
        self.assertEqual(str(detected[0]["handProfile"]), "unknown")
        self.assertNotIn("/dev/cu.usbmodemSECOND", probed_targets)


if __name__ == "__main__":
    unittest.main()
