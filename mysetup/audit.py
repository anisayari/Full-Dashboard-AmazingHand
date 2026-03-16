from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import hand_expected_ids
from .controller import AHController
from .device_detect import list_serial_devices

APP_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = APP_ROOT / "reports"


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _stamp_now() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _expected_ids(config: dict, expected_hands: Iterable[str]) -> list[int]:
    ids: set[int] = set()
    for hand in expected_hands:
        try:
            ids.update(hand_expected_ids(config, hand))
        except Exception:
            continue
    return sorted(ids)


def run_hardware_audit(
    controller: AHController,
    config: dict,
    *,
    expected_hands: Iterable[str] = ("right", "left"),
    scans: int = 3,
    scan_delay_s: float = 0.2,
    read_retries: int = 3,
) -> dict[str, Any]:
    scans = max(1, min(int(scans), 10))
    expected_hands = [h for h in expected_hands if h in {"right", "left"}] or ["right", "left"]

    scan_min = _safe_int(config.get("scan", {}).get("min_id", 1), 1)
    scan_max = _safe_int(config.get("scan", {}).get("max_id", 30), 30)

    report: dict[str, Any] = {
        "version": 1,
        "timestamp_utc": _iso_now(),
        "serial": {
            "port": controller.serial_port,
            "baudrate": controller.baudrate,
            "timeout": controller.timeout,
        },
        "scan": {
            "min_id": scan_min,
            "max_id": scan_max,
            "passes": scans,
            "delay_s": scan_delay_s,
        },
        "expected_hands": expected_hands,
        "ports_snapshot": [
            {
                "device": d.device,
                "board_type": d.board_type,
                "vid_pid": d.vid_pid,
                "description": d.description,
                "manufacturer": d.manufacturer,
            }
            for d in list_serial_devices()
        ],
    }

    scan_passes: list[dict[str, Any]] = []
    ids_union: set[int] = set()
    ids_intersection: set[int] | None = None

    for i in range(scans):
        t0 = time.perf_counter()
        ids = controller.scan_ids(scan_min, scan_max)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        ids_sorted = sorted(ids)

        scan_passes.append(
            {
                "pass": i + 1,
                "elapsed_ms": elapsed_ms,
                "ids": ids_sorted,
            }
        )

        ids_union.update(ids_sorted)
        if ids_intersection is None:
            ids_intersection = set(ids_sorted)
        else:
            ids_intersection &= set(ids_sorted)

        if i < scans - 1:
            time.sleep(max(0.0, float(scan_delay_s)))

    stable_ids = sorted(ids_intersection or set())
    discovered_ids = sorted(ids_union)

    expected_ids = _expected_ids(config, expected_hands)
    expected_set = set(expected_ids)
    discovered_set = set(discovered_ids)

    missing_expected = sorted(expected_set - discovered_set)
    unexpected_ids = sorted(discovered_set - expected_set)

    per_id: dict[str, Any] = {}
    for motor_id in discovered_ids:
        samples_ms: list[float] = []
        samples_deg: list[float] = []
        errors: list[str] = []

        for _ in range(max(1, int(read_retries))):
            t0 = time.perf_counter()
            try:
                deg = controller.read_motor_deg(motor_id)
                dt_ms = (time.perf_counter() - t0) * 1000
                samples_ms.append(round(dt_ms, 2))
                samples_deg.append(round(float(deg), 3))
            except Exception as exc:
                errors.append(str(exc))
            time.sleep(0.02)

        ok_reads = len(samples_deg)
        fail_reads = len(errors)
        avg_ms = round(sum(samples_ms) / len(samples_ms), 2) if samples_ms else None

        per_id[str(motor_id)] = {
            "id": motor_id,
            "ok_reads": ok_reads,
            "fail_reads": fail_reads,
            "avg_read_ms": avg_ms,
            "positions_deg": samples_deg,
            "errors": errors,
        }

    issues: list[dict[str, str]] = []
    if not discovered_ids:
        issues.append(
            {
                "level": "critical",
                "message": "No servo responded on bus. Check power, wiring, baudrate, and bridge firmware.",
            }
        )

    if missing_expected:
        issues.append(
            {
                "level": "warning",
                "message": f"Missing expected IDs: {missing_expected}",
            }
        )

    if unexpected_ids:
        issues.append(
            {
                "level": "info",
                "message": f"Unexpected IDs detected: {unexpected_ids}",
            }
        )

    flaky_ids = [
        int(k)
        for k, v in per_id.items()
        if _safe_int(v.get("ok_reads"), 0) > 0 and _safe_int(v.get("fail_reads"), 0) > 0
    ]
    if flaky_ids:
        issues.append(
            {
                "level": "warning",
                "message": f"Intermittent read errors on IDs: {sorted(flaky_ids)}",
            }
        )

    if scans > 1 and stable_ids != discovered_ids:
        issues.append(
            {
                "level": "warning",
                "message": (
                    "IDs are not stable across scan passes "
                    f"(stable={stable_ids}, discovered={discovered_ids})"
                ),
            }
        )

    report["results"] = {
        "scan_passes": scan_passes,
        "stable_ids": stable_ids,
        "discovered_ids": discovered_ids,
        "expected_ids": expected_ids,
        "missing_expected": missing_expected,
        "unexpected_ids": unexpected_ids,
        "per_id": per_id,
        "issues": issues,
        "ok": not any(x.get("level") == "critical" for x in issues),
    }

    return report


def render_audit_report(report: dict[str, Any]) -> str:
    serial = report.get("serial", {})
    results = report.get("results", {})

    lines: list[str] = []
    lines.append("AmazingHand Hardware Audit")
    lines.append("=" * 28)
    lines.append(f"Timestamp UTC: {report.get('timestamp_utc', '')}")
    lines.append(
        f"Serial: {serial.get('port', '')} @ {serial.get('baudrate', '')} (timeout={serial.get('timeout', '')})"
    )
    lines.append(f"Expected hands: {', '.join(report.get('expected_hands', []))}")
    lines.append("")

    lines.append(f"Discovered IDs: {results.get('discovered_ids', [])}")
    lines.append(f"Stable IDs: {results.get('stable_ids', [])}")
    lines.append(f"Expected IDs: {results.get('expected_ids', [])}")
    lines.append(f"Missing expected: {results.get('missing_expected', [])}")
    lines.append(f"Unexpected IDs: {results.get('unexpected_ids', [])}")
    lines.append("")

    lines.append("Scan Passes:")
    for item in results.get("scan_passes", []):
        lines.append(
            f"- pass {item.get('pass')}: {item.get('ids', [])} ({item.get('elapsed_ms', '?')} ms)"
        )

    lines.append("")
    lines.append("Per-ID diagnostics:")
    per_id = results.get("per_id", {})
    for key in sorted(per_id, key=lambda x: int(x)):
        item = per_id[key]
        lines.append(
            f"- ID {item.get('id')}: ok_reads={item.get('ok_reads')} fail_reads={item.get('fail_reads')} "
            f"avg_read_ms={item.get('avg_read_ms')} positions_deg={item.get('positions_deg')}"
        )

    lines.append("")
    lines.append("Issues:")
    issues = results.get("issues", [])
    if not issues:
        lines.append("- none")
    else:
        for issue in issues:
            lines.append(f"- [{issue.get('level', 'info').upper()}] {issue.get('message', '')}")

    lines.append("")
    lines.append(f"Overall OK: {results.get('ok', False)}")

    return "\n".join(lines)


def save_audit_report(report: dict[str, Any], *, filename: str | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not filename:
        filename = f"audit-{_stamp_now()}.json"

    out_path = REPORTS_DIR / filename
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    return out_path
