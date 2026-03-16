from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import (
    ESP32_WIFI_DEFAULT_DEVICE_HOST,
    ESP32_WIFI_DEFAULT_PASSWORD,
    ESP32_WIFI_DEFAULT_SSID,
    ESP32_WIFI_DEFAULT_TCP_PORT,
    _esp32_wifi_build_flags,
    _normalize_esp32_firmware_wifi,
    app,
    state,
)


class Esp32FirmwareWifiConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        with state.lock:
            self._original_config = state.config
            state.config = {}
        self.client = TestClient(app)

    def tearDown(self) -> None:
        with state.lock:
            state.config = self._original_config

    def test_normalize_uses_defaults(self) -> None:
        normalized = _normalize_esp32_firmware_wifi({})
        self.assertEqual(normalized["ssid"], ESP32_WIFI_DEFAULT_SSID)
        self.assertEqual(normalized["password"], ESP32_WIFI_DEFAULT_PASSWORD)
        self.assertEqual(normalized["tcp_port"], ESP32_WIFI_DEFAULT_TCP_PORT)
        self.assertEqual(normalized["device_host"], ESP32_WIFI_DEFAULT_DEVICE_HOST)

    def test_wifi_flags_are_built_with_quoted_values(self) -> None:
        flags = _esp32_wifi_build_flags(ssid="Home WiFi", password="abc123", tcp_port=7777)
        self.assertIn('-DWIFI_SSID="Home WiFi"', flags)
        self.assertIn('-DWIFI_PASSWORD="abc123"', flags)
        self.assertIn('-DTCP_PORT=7777', flags)

    def test_wifi_config_endpoint_get_and_post(self) -> None:
        with patch("api.app.save_user_config") as save_mock:
            get_res = self.client.get("/api/esp32/firmware/wifi")
            self.assertEqual(get_res.status_code, 200)
            get_payload = get_res.json()
            self.assertEqual(get_payload["ssid"], ESP32_WIFI_DEFAULT_SSID)
            self.assertEqual(get_payload["password"], ESP32_WIFI_DEFAULT_PASSWORD)
            self.assertEqual(get_payload["tcp_port"], ESP32_WIFI_DEFAULT_TCP_PORT)
            self.assertEqual(get_payload["device_host"], ESP32_WIFI_DEFAULT_DEVICE_HOST)
            self.assertTrue(save_mock.called)

            post_res = self.client.post(
                "/api/esp32/firmware/wifi",
                json={"ssid": "LabNet", "password": "secret42", "tcp_port": 8899, "device_host": "192.168.1.44"},
            )
            self.assertEqual(post_res.status_code, 200)
            post_payload = post_res.json()
            self.assertEqual(post_payload["ssid"], "LabNet")
            self.assertEqual(post_payload["password"], "secret42")
            self.assertEqual(post_payload["tcp_port"], 8899)
            self.assertEqual(post_payload["device_host"], "192.168.1.44")

            with state.lock:
                saved = state.config.get("esp32_firmware_wifi", {})
            self.assertEqual(saved.get("ssid"), "LabNet")
            self.assertEqual(saved.get("password"), "secret42")
            self.assertEqual(saved.get("tcp_port"), 8899)
            self.assertEqual(saved.get("device_host"), "192.168.1.44")


if __name__ == "__main__":
    unittest.main()
