#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"


def _quote_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(x) for x in cmd)


def _spawn(cmd: list[str], cwd: Path) -> subprocess.Popen[bytes]:
    kwargs: dict[str, object] = {
        "cwd": str(cwd),
        "stdout": None,
        "stderr": None,
    }

    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    else:
        kwargs["start_new_session"] = True

    return subprocess.Popen(cmd, **kwargs)


def _stop_process(proc: subprocess.Popen[bytes] | None, name: str, grace_s: float = 4.0) -> None:
    if proc is None or proc.poll() is not None:
        return

    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        else:
            os.killpg(proc.pid, signal.SIGINT)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass

    deadline = time.time() + grace_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)

    try:
        if os.name == "nt":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_check(cmd: list[str], cwd: Path, label: str) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed (code={proc.returncode})\n"
            f"command: {_quote_cmd(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )


def _missing_python_modules(modules: list[str]) -> list[str]:
    missing: list[str] = []
    for name in modules:
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    return missing


def _tool_path(name: str) -> str:
    return shutil.which(name) or ""


def _safe_int(text: str) -> int | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except Exception:
        return None


def _process_rows() -> list[tuple[int, int, str]]:
    if os.name == "nt":
        return []
    proc = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,command="],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    rows: list[tuple[int, int, str]] = []
    if proc.returncode != 0:
        return rows
    for line in proc.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid = _safe_int(parts[0])
        ppid = _safe_int(parts[1])
        if pid is None or ppid is None:
            continue
        rows.append((pid, ppid, parts[2].strip()))
    return rows


def _process_index() -> dict[int, tuple[int, str]]:
    return {pid: (ppid, command) for pid, ppid, command in _process_rows()}


def _looks_like_stack_parent(command: str) -> bool:
    text = command.strip().lower()
    if not text:
        return False
    return any(token in text for token in ("uvicorn", "vite", "npm run dev", "node ", "python "))


def _listening_pids(port: int) -> list[int]:
    lsof = _tool_path("lsof")
    if not lsof or port <= 0:
        return []
    proc = subprocess.run(
        [lsof, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode not in {0, 1}:
        return []
    seen: set[int] = set()
    pids: list[int] = []
    for line in proc.stdout.splitlines():
        pid = _safe_int(line)
        if pid is None or pid <= 0 or pid == os.getpid() or pid in seen:
            continue
        seen.add(pid)
        pids.append(pid)
    return pids


def _port_bindable(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _terminate_pid(pid: int, grace_s: float = 3.0) -> None:
    if pid <= 0:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        return

    deadline = time.time() + grace_s
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except Exception:
            break
        time.sleep(0.1)

    try:
        os.kill(pid, signal.SIGKILL)
    except Exception:
        pass


def _free_port(host: str, port: int, label: str) -> None:
    if port <= 0 or _port_bindable(host, port):
        return

    print(f"[preflight] {label} port {port} is busy, stopping existing listener(s)...")
    deadline = time.time() + 8.0
    while time.time() < deadline:
        pids = _listening_pids(port)
        if not pids:
            if _port_bindable(host, port):
                print(f"[preflight] {label} port {port} is now free")
                return
            time.sleep(0.2)
            continue

        proc_index = _process_index()
        targets: list[int] = []
        seen: set[int] = set()
        for pid in pids:
            if pid not in seen:
                targets.append(pid)
                seen.add(pid)
            parent = proc_index.get(pid)
            if parent is None:
                continue
            ppid, _ = parent
            parent_info = proc_index.get(ppid)
            if parent_info is None:
                continue
            _, parent_command = parent_info
            if ppid > 1 and ppid not in seen and _looks_like_stack_parent(parent_command):
                targets.append(ppid)
                seen.add(ppid)

        print(f"[preflight] {label} port {port}: killing pid(s) {', '.join(str(pid) for pid in targets)}")
        for pid in targets:
            _terminate_pid(pid)
        time.sleep(0.2)
        if _port_bindable(host, port):
            print(f"[preflight] {label} port {port} is now free")
            return

    raise RuntimeError(f"{label} port {port} is still busy after cleanup")


def _check_esp32_core(arduino_cli_path: str) -> bool:
    if not arduino_cli_path:
        return False
    proc = subprocess.run(
        [arduino_cli_path, "core", "list"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    text = f"{proc.stdout}\n{proc.stderr}".lower()
    return "esp32:esp32" in text


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start the Full Dashboard AmazingHand backend API (FastAPI) and web UI (Vite) together."
    )
    parser.add_argument("--api-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8765)
    parser.add_argument("--web-host", default="127.0.0.1")
    parser.add_argument("--web-port", type=int, default=5173)
    parser.add_argument(
        "--skip-install-checks",
        action="store_true",
        help="Skip npm dependency check (faster startup if already installed)",
    )
    args = parser.parse_args()

    package_json = WEB_DIR / "package.json"
    if not package_json.exists():
        print(f"Missing frontend package file: {package_json}", file=sys.stderr)
        return 2

    missing = _missing_python_modules(["fastapi", "uvicorn", "serial", "rustypot", "numpy", "sklearn", "torch"])
    if missing:
        print(
            "[setup] Missing Python modules: "
            + ", ".join(missing)
            + "\nRun:\n"
            + f"  {sys.executable} -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 2

    node = _tool_path("node")
    npm = _tool_path("npm")
    if not node or not npm:
        print(
            "[setup] Missing required Node.js tools.\n"
            f"node: {'found' if node else 'missing'}\n"
            f"npm: {'found' if npm else 'missing'}\n"
            "Install Node.js + npm, then retry.",
            file=sys.stderr,
        )
        return 2

    arduino_cli = _tool_path("arduino-cli")
    esp32_core_ok = _check_esp32_core(arduino_cli) if arduino_cli else False
    print("[check] Python deps: OK (fastapi, uvicorn, serial, rustypot)")
    print("[check] Node tools: OK (node, npm)")
    if not arduino_cli:
        print("[check] Optional tool missing: arduino-cli (ESP32 flash button will be unavailable)")
        print("        Install with: brew install arduino-cli")
    elif not esp32_core_ok:
        print("[check] Optional setup missing: arduino-cli found but ESP32 core is not installed")
        print("        Install with: arduino-cli core update-index && arduino-cli core install esp32:esp32")
    else:
        print("[check] Optional flash tool: OK (arduino-cli + ESP32 core)")

    if not args.skip_install_checks:
        node_modules = WEB_DIR / "node_modules"
        if not node_modules.exists():
            print("[setup] Installing frontend dependencies with npm install...")
            _run_check(["npm", "install"], WEB_DIR, "npm install")

    _free_port(args.api_host, args.api_port, "API")
    _free_port(args.web_host, args.web_port, "WEB")

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "api.app:app",
        "--host",
        args.api_host,
        "--port",
        str(args.api_port),
    ]

    frontend_cmd = [
        "npm",
        "run",
        "dev",
        "--",
        "--host",
        args.web_host,
        "--port",
        str(args.web_port),
    ]

    print("[start] Backend:", _quote_cmd(backend_cmd))
    print("[start] Frontend:", _quote_cmd(frontend_cmd))

    backend = None
    frontend = None

    try:
        backend = _spawn(backend_cmd, ROOT)
        time.sleep(0.5)

        if backend.poll() is not None:
            print("Backend exited immediately.", file=sys.stderr)
            return backend.returncode or 1

        frontend = _spawn(frontend_cmd, WEB_DIR)
        time.sleep(0.5)

        if frontend.poll() is not None:
            print("Frontend exited immediately.", file=sys.stderr)
            return frontend.returncode or 1

        print(f"[ready] API:  http://{args.api_host}:{args.api_port}")
        print(f"[ready] WEB:  http://{args.web_host}:{args.web_port}")
        print("[ready] Press Ctrl+C once to stop both services.")

        while True:
            if backend.poll() is not None:
                code = backend.returncode or 1
                print(f"Backend exited with code {code}", file=sys.stderr)
                return code
            if frontend.poll() is not None:
                code = frontend.returncode or 1
                print(f"Frontend exited with code {code}", file=sys.stderr)
                return code
            time.sleep(0.3)

    except KeyboardInterrupt:
        print("\n[stop] Ctrl+C received, stopping services...")
        return 0
    finally:
        _stop_process(frontend, "frontend")
        _stop_process(backend, "backend")


if __name__ == "__main__":
    raise SystemExit(main())
