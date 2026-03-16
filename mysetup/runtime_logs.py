from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_ROOT = ROOT / "logs"


def _safe_json(data: Any) -> str:
    try:
        return json.dumps(data, ensure_ascii=True, sort_keys=True)
    except Exception:
        return json.dumps({"repr": repr(data)}, ensure_ascii=True)


@dataclass(frozen=True)
class RunLogPaths:
    root: Path
    run_dir: Path
    backend_log: Path
    requests_log: Path
    frontend_log: Path
    meta_json: Path


class RunLogger:
    def __init__(self) -> None:
        env_root = str(os.getenv("MYSETUP_LOG_ROOT", "") or "").strip()
        root = Path(env_root).expanduser() if env_root else DEFAULT_LOG_ROOT
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_name = f"run-{stamp}-pid{os.getpid()}"
        run_dir = root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        self.paths = RunLogPaths(
            root=root,
            run_dir=run_dir,
            backend_log=run_dir / "backend.log",
            requests_log=run_dir / "requests.log",
            frontend_log=run_dir / "frontend.log",
            meta_json=run_dir / "meta.json",
        )
        self._lock = threading.Lock()
        self._enabled = str(os.getenv("MYSETUP_LOGS_ENABLED", "1") or "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }
        for path in (self.paths.backend_log, self.paths.requests_log, self.paths.frontend_log):
            path.touch(exist_ok=True)

        meta = {
            "pid": os.getpid(),
            "started_at_epoch_ms": int(time.time() * 1000),
            "started_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cwd": os.getcwd(),
            "log_root": str(self.paths.root),
            "run_dir": str(self.paths.run_dir),
            "backend_log": str(self.paths.backend_log),
            "requests_log": str(self.paths.requests_log),
            "frontend_log": str(self.paths.frontend_log),
        }
        self.paths.meta_json.write_text(_safe_json(meta) + "\n", encoding="utf-8")
        self.write_backend("INFO", "run logger initialized", meta)

    def _line(self, level: str, category: str, message: str, data: Any | None) -> str:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        payload = _safe_json(data) if data is not None else "{}"
        return f"{stamp} [{level}] [{category}] {message} | data={payload}\n"

    def _append(self, path: Path, text: str) -> None:
        if not self._enabled:
            return
        with self._lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(text)

    def write_backend(self, level: str, message: str, data: Any | None = None) -> None:
        self._append(self.paths.backend_log, self._line(level, "backend", message, data))

    def write_request(self, level: str, message: str, data: Any | None = None) -> None:
        self._append(self.paths.requests_log, self._line(level, "request", message, data))

    def write_frontend(self, level: str, message: str, data: Any | None = None) -> None:
        self._append(self.paths.frontend_log, self._line(level, "frontend", message, data))

    def context(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "root": str(self.paths.root),
            "run_dir": str(self.paths.run_dir),
            "backend_log": str(self.paths.backend_log),
            "requests_log": str(self.paths.requests_log),
            "frontend_log": str(self.paths.frontend_log),
            "meta_json": str(self.paths.meta_json),
        }


_LOGGER_SINGLETON: RunLogger | None = None
_SINGLETON_LOCK = threading.Lock()


def get_run_logger() -> RunLogger:
    global _LOGGER_SINGLETON
    if _LOGGER_SINGLETON is not None:
        return _LOGGER_SINGLETON
    with _SINGLETON_LOCK:
        if _LOGGER_SINGLETON is None:
            _LOGGER_SINGLETON = RunLogger()
    return _LOGGER_SINGLETON
