#!/usr/bin/env python3
from __future__ import annotations

import threading
import time
import tkinter as tk
import signal
from pathlib import Path
from tkinter import messagebox, ttk
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mysetup.config import hand_expected_ids, hand_middle_positions, load_config, save_user_config
from mysetup.controller import AHController, SetupError
from mysetup.device_detect import (
    SerialDeviceInfo,
    auto_connect_candidates,
    choose_best_port,
    list_serial_devices,
)
from mysetup.sequential_test import SequentialHandTester
from mysetup.audit import render_audit_report, run_hardware_audit, save_audit_report


class SetupGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AmazingHand - Full Dashboard")
        self.geometry("1320x860")

        self.config_data = load_config()
        self.controller: AHController | None = None
        self.connected_port = ""

        self.port_devices: dict[str, SerialDeviceInfo] = {}
        self.last_scan_ids: list[int] = []

        self.monitor_running = False
        self.monitor_job: str | None = None
        self.hotplug_job: str | None = None
        self.probe_inflight = False
        self.last_auto_bus_probe_ts = 0.0
        self.auto_bus_probe_interval_s = 4.0

        self.port_var = tk.StringVar(value=str(self.config_data["serial"].get("port", "")))
        self.baud_var = tk.StringVar(value=str(self.config_data["serial"].get("baudrate", 1_000_000)))
        self.timeout_var = tk.StringVar(value=str(self.config_data["serial"].get("timeout", 0.1)))
        self.hand_var = tk.StringVar(value="right")
        self.old_id_var = tk.StringVar()
        self.new_id_var = tk.StringVar()

        self.auto_refresh_var = tk.BooleanVar(value=True)
        self.auto_connect_var = tk.BooleanVar(value=True)
        self.auto_bus_probe_var = tk.BooleanVar(value=True)

        self.status_var = tk.StringVar(value="Disconnected - waiting for serial device")
        self.interface_var = tk.StringVar(value="Interface: not probed")
        self.bus_var = tk.StringVar(value="Servo bus: unknown")
        self.scan_label_var = tk.StringVar(value="Found IDs: []")
        self.connection_diag_wait_var = tk.StringVar(value="8")
        self.connection_diag_status_var = tk.StringVar(value="Connection audit: idle")
        self.connection_audit_running = False
        self.connection_audit_countdown_job: str | None = None

        self.max_speed_var = tk.StringVar()
        self.close_angle_var = tk.StringVar()
        self.open_angle_var = tk.StringVar()
        self.probe_interval_var = tk.StringVar(value=str(self.auto_bus_probe_interval_s))
        self.audit_scans_var = tk.StringVar(value="3")
        self.audit_expect_right_var = tk.BooleanVar(value=True)
        self.audit_expect_left_var = tk.BooleanVar(value=True)
        self.audit_last_report_var = tk.StringVar(value="Last report: none")

        self.id_vars = [tk.StringVar() for _ in range(8)]
        self.mid_vars = [tk.StringVar() for _ in range(8)]

        self.tabs: dict[str, ttk.Frame] = {}
        self._closing = False

        self._configure_ui_style()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.request_exit)
        self.bind_all("<Control-q>", lambda _e: self.request_exit())
        self.bind_all("<Command-q>", lambda _e: self.request_exit())
        self.load_hand_fields("right")
        self._load_safety_fields()
        self.refresh_ports(silent=False)
        self._start_hotplug_loop()
        self.after(150, self._bring_to_front)

    # ---------------- UI ----------------

    def _configure_ui_style(self) -> None:
        # Increase button hit area for more forgiving clicks on macOS trackpads.
        style = ttk.Style(self)
        try:
            style.theme_use("aqua")
        except Exception:
            pass
        style.configure("TButton", padding=(12, 8))
        style.configure("TCheckbutton", padding=(6, 4))
        style.configure("TLabelframe", padding=(6, 6))

    def _build_ui(self) -> None:
        self._build_menu()

        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        status = ttk.LabelFrame(root, text="Status")
        status.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(status, textvariable=self.status_var).pack(anchor="w", padx=6, pady=(4, 1))
        ttk.Label(status, textvariable=self.interface_var).pack(anchor="w", padx=6, pady=1)
        ttk.Label(status, textvariable=self.bus_var).pack(anchor="w", padx=6, pady=(1, 4))

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tabs["connection"] = ttk.Frame(self.notebook)
        self.tabs["setup"] = ttk.Frame(self.notebook)
        self.tabs["run"] = ttk.Frame(self.notebook)
        self.tabs["monitor"] = ttk.Frame(self.notebook)
        self.tabs["audit"] = ttk.Frame(self.notebook)

        self.notebook.add(self.tabs["connection"], text="Connection")
        self.notebook.add(self.tabs["setup"], text="Setup")
        self.notebook.add(self.tabs["run"], text="Run")
        self.notebook.add(self.tabs["monitor"], text="Monitor")
        self.notebook.add(self.tabs["audit"], text="Audit")

        self._build_connection_tab(self.tabs["connection"])
        self._build_setup_tab(self.tabs["setup"])
        self._build_run_tab(self.tabs["run"])
        self._build_monitor_tab(self.tabs["monitor"])
        self._build_audit_tab(self.tabs["audit"])

        logs = ttk.LabelFrame(root, text="Logs")
        logs.pack(fill=tk.BOTH, expand=False, pady=(8, 0))
        ttk.Button(logs, text="Clear Logs", command=self.clear_logs).pack(anchor="e", padx=6, pady=(6, 0))
        self.log_text = tk.Text(logs, height=10)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def _build_menu(self) -> None:
        menubar = tk.Menu(self)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Quit", accelerator="Ctrl+Q", command=self.request_exit)
        menubar.add_cascade(label="File", menu=file_menu)

        mode_menu = tk.Menu(menubar, tearoff=0)
        mode_menu.add_command(label="Connection", command=lambda: self.select_mode("connection"))
        mode_menu.add_command(label="Setup", command=lambda: self.select_mode("setup"))
        mode_menu.add_command(label="Run", command=lambda: self.select_mode("run"))
        mode_menu.add_command(label="Monitor", command=lambda: self.select_mode("monitor"))
        mode_menu.add_command(label="Audit", command=lambda: self.select_mode("audit"))
        menubar.add_cascade(label="Mode", menu=mode_menu)

        actions_menu = tk.Menu(menubar, tearoff=0)
        actions_menu.add_command(label="Detect + Connect Best", command=self.detect_and_connect_best)
        actions_menu.add_command(label="Run Connection Audit", command=self.run_connection_audit)
        actions_menu.add_command(label="Probe Servo Bus", command=self.probe_current_port)
        actions_menu.add_command(label="Run Guided Setup", command=self.run_guided_setup)
        actions_menu.add_command(label="Run Automated Audit", command=self.run_automated_audit)
        actions_menu.add_separator()
        actions_menu.add_command(label="Save Config", command=self.save_global_config)
        menubar.add_cascade(label="Actions", menu=actions_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="ESP32 Bridge Notes", command=self.show_esp32_bridge_notes)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.config(menu=menubar)

    def _build_connection_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=2)
        tab.rowconfigure(4, weight=1)

        controls = ttk.LabelFrame(tab, text="Serial Controls")
        controls.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 6))

        ttk.Label(controls, text="Port").grid(row=0, column=0, padx=4, pady=6, sticky="w")
        self.port_combo = ttk.Combobox(controls, textvariable=self.port_var, width=34, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=4, pady=6, sticky="w")

        ttk.Label(controls, text="Baud").grid(row=0, column=2, padx=4, pady=6, sticky="w")
        ttk.Entry(controls, textvariable=self.baud_var, width=10).grid(row=0, column=3, padx=4, pady=6, sticky="w")

        ttk.Label(controls, text="Timeout").grid(row=0, column=4, padx=4, pady=6, sticky="w")
        ttk.Entry(controls, textvariable=self.timeout_var, width=8).grid(row=0, column=5, padx=4, pady=6, sticky="w")

        ttk.Checkbutton(controls, text="Auto-refresh ports", variable=self.auto_refresh_var).grid(
            row=0, column=6, padx=8, pady=6
        )
        ttk.Checkbutton(controls, text="Auto-connect on plug", variable=self.auto_connect_var).grid(
            row=0, column=7, padx=8, pady=6
        )
        ttk.Checkbutton(controls, text="Auto-probe bus", variable=self.auto_bus_probe_var).grid(
            row=0, column=8, padx=8, pady=6
        )

        buttons = ttk.Frame(tab)
        buttons.grid(row=1, column=0, sticky="w", padx=8, pady=(0, 6))

        ttk.Button(buttons, text="Refresh", command=lambda: self.refresh_ports(silent=False)).grid(
            row=0, column=0, padx=4, pady=4
        )
        ttk.Button(buttons, text="Detect + Connect Best", command=self.detect_and_connect_best).grid(
            row=0, column=1, padx=4, pady=4
        )
        ttk.Button(buttons, text="Connect / Disconnect", command=self.toggle_connection).grid(
            row=0, column=2, padx=4, pady=4
        )
        ttk.Button(buttons, text="Probe Servo Bus", command=self.probe_current_port).grid(
            row=0, column=3, padx=4, pady=4
        )
        ttk.Label(buttons, text="Audit wait (s)").grid(row=0, column=4, padx=(14, 4), pady=4, sticky="w")
        ttk.Entry(buttons, textvariable=self.connection_diag_wait_var, width=6).grid(
            row=0, column=5, padx=4, pady=4
        )
        ttk.Button(buttons, text="Auto Diagnose ESP32", command=self.run_connection_audit).grid(
            row=0, column=6, padx=4, pady=4
        )

        hint = ttk.Label(
            tab,
            text=(
                "Si tu utilises ESP32 -> ordinateur: il faut un firmware bridge UART passthrough "
                "vers le bus Feetech (sinon le probe IDs restera vide)."
            ),
            wraplength=980,
        )
        hint.grid(row=3, column=0, sticky="w", padx=8, pady=(2, 6))

        ports_frame = ttk.LabelFrame(tab, text="Detected Ports")
        ports_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 6))
        ports_frame.columnconfigure(0, weight=1)
        ports_frame.rowconfigure(0, weight=1)

        columns = ("port", "type", "vidpid", "description")
        self.ports_tree = ttk.Treeview(ports_frame, columns=columns, show="headings", height=12)
        self.ports_tree.heading("port", text="Port")
        self.ports_tree.heading("type", text="Type")
        self.ports_tree.heading("vidpid", text="VID:PID")
        self.ports_tree.heading("description", text="Description")

        self.ports_tree.column("port", width=230, anchor="w")
        self.ports_tree.column("type", width=180, anchor="w")
        self.ports_tree.column("vidpid", width=100, anchor="center")
        self.ports_tree.column("description", width=560, anchor="w")

        scroll = ttk.Scrollbar(ports_frame, orient="vertical", command=self.ports_tree.yview)
        self.ports_tree.configure(yscrollcommand=scroll.set)

        self.ports_tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        diag_frame = ttk.LabelFrame(tab, text="Connection Audit Report")
        diag_frame.grid(row=4, column=0, sticky="nsew", padx=8, pady=(0, 8))
        diag_frame.columnconfigure(0, weight=1)
        diag_frame.rowconfigure(1, weight=1)

        ttk.Label(diag_frame, textvariable=self.connection_diag_status_var).grid(
            row=0, column=0, padx=6, pady=(6, 2), sticky="w"
        )

        self.connection_diag_text = tk.Text(diag_frame, height=8)
        self.connection_diag_text.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def _build_setup_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)

        top = ttk.LabelFrame(tab, text="Setup Steps")
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 6))

        ttk.Button(top, text="Run Guided Setup", command=self.run_guided_setup).grid(
            row=0, column=0, padx=4, pady=6
        )
        ttk.Button(top, text="Scan IDs", command=self.scan_ids).grid(row=0, column=1, padx=4, pady=6)
        ttk.Button(top, text="Save Config", command=self.save_global_config).grid(row=0, column=2, padx=4, pady=6)
        ttk.Label(top, textvariable=self.scan_label_var).grid(row=0, column=3, padx=8, pady=6, sticky="w")

        controls = ttk.LabelFrame(tab, text="IDs + Calibration")
        controls.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 6))

        ttk.Label(controls, text="Hand").grid(row=0, column=0, padx=4, pady=4, sticky="w")
        hand_combo = ttk.Combobox(
            controls,
            textvariable=self.hand_var,
            values=["right", "left"],
            width=10,
            state="readonly",
        )
        hand_combo.grid(row=0, column=1, padx=4, pady=4, sticky="w")
        hand_combo.bind("<<ComboboxSelected>>", self.on_hand_change)

        ttk.Button(controls, text="Torque Free", command=self.torque_free_hand).grid(row=0, column=2, padx=4, pady=4)
        ttk.Button(controls, text="Torque On", command=self.torque_on_hand).grid(row=0, column=3, padx=4, pady=4)
        ttk.Button(controls, text="Capture Middle From Current", command=self.capture_middle_current).grid(
            row=0, column=4, padx=4, pady=4
        )

        ttk.Label(controls, text="Old ID").grid(row=0, column=5, padx=4, pady=4)
        ttk.Entry(controls, textvariable=self.old_id_var, width=6).grid(row=0, column=6, padx=4, pady=4)
        ttk.Label(controls, text="New ID").grid(row=0, column=7, padx=4, pady=4)
        ttk.Entry(controls, textvariable=self.new_id_var, width=6).grid(row=0, column=8, padx=4, pady=4)
        ttk.Button(controls, text="Change ID", command=self.change_single_id).grid(row=0, column=9, padx=4, pady=4)
        ttk.Button(controls, text="Auto-map Hand", command=self.auto_map_selected_hand).grid(
            row=0, column=10, padx=4, pady=4
        )

        table = ttk.LabelFrame(tab, text="Hand Motor Map")
        table.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 8))

        headers = ["Motor idx", "ID", "Middle (deg)"]
        for col, text in enumerate(headers):
            ttk.Label(table, text=text).grid(row=0, column=col, padx=4, pady=4, sticky="w")

        for i in range(8):
            ttk.Label(table, text=str(i + 1)).grid(row=1 + i, column=0, padx=4, pady=3, sticky="w")
            ttk.Entry(table, textvariable=self.id_vars[i], width=10).grid(row=1 + i, column=1, padx=4, pady=3)
            ttk.Entry(table, textvariable=self.mid_vars[i], width=14).grid(row=1 + i, column=2, padx=4, pady=3)

        ttk.Button(table, text="Save Selected Hand Config", command=self.save_hand_fields).grid(
            row=9, column=0, columnspan=3, sticky="ew", padx=4, pady=8
        )

    def _build_run_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)

        run = ttk.LabelFrame(tab, text="Run Motions")
        run.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 6))

        ttk.Label(run, text="Hand").grid(row=0, column=0, padx=4, pady=6, sticky="w")
        hand_combo = ttk.Combobox(run, textvariable=self.hand_var, values=["right", "left"], width=10, state="readonly")
        hand_combo.grid(row=0, column=1, padx=4, pady=6, sticky="w")
        hand_combo.bind("<<ComboboxSelected>>", self.on_hand_change)

        ttk.Button(run, text="Open Selected Hand", command=self.open_selected_hand).grid(row=0, column=2, padx=4, pady=6)
        ttk.Button(run, text="Close Selected Hand", command=self.close_selected_hand).grid(row=0, column=3, padx=4, pady=6)
        ttk.Button(run, text="Test Selected Hand", command=self.test_selected_hand).grid(row=0, column=4, padx=4, pady=6)
        ttk.Button(run, text="Test Right Then Left", command=self.test_sequential).grid(row=0, column=5, padx=4, pady=6)

        safety = ttk.LabelFrame(tab, text="Safety Profile")
        safety.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))

        ttk.Label(safety, text="Max speed").grid(row=0, column=0, padx=4, pady=6, sticky="w")
        ttk.Entry(safety, textvariable=self.max_speed_var, width=8).grid(row=0, column=1, padx=4, pady=6)

        ttk.Label(safety, text="Close angle deg").grid(row=0, column=2, padx=4, pady=6, sticky="w")
        ttk.Entry(safety, textvariable=self.close_angle_var, width=8).grid(row=0, column=3, padx=4, pady=6)

        ttk.Label(safety, text="Open angle deg").grid(row=0, column=4, padx=4, pady=6, sticky="w")
        ttk.Entry(safety, textvariable=self.open_angle_var, width=8).grid(row=0, column=5, padx=4, pady=6)

        ttk.Button(safety, text="Apply Safety", command=self.apply_safety_fields).grid(row=0, column=6, padx=6, pady=6)
        ttk.Button(safety, text="Reload From Config", command=self._load_safety_fields).grid(
            row=0, column=7, padx=6, pady=6
        )

    def _build_monitor_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        top = ttk.LabelFrame(tab, text="Monitor Controls")
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 6))

        ttk.Button(top, text="Start Monitor", command=self.start_monitor).grid(row=0, column=0, padx=4, pady=6)
        ttk.Button(top, text="Stop Monitor", command=self.stop_monitor).grid(row=0, column=1, padx=4, pady=6)

        ttk.Label(top, text="Auto-probe interval (s)").grid(row=0, column=2, padx=4, pady=6, sticky="w")
        ttk.Entry(top, textvariable=self.probe_interval_var, width=8).grid(row=0, column=3, padx=4, pady=6)
        ttk.Button(top, text="Apply Interval", command=self.apply_probe_interval).grid(row=0, column=4, padx=4, pady=6)

        box = ttk.LabelFrame(tab, text="Live Data")
        box.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)

        self.monitor_text = tk.Text(box)
        self.monitor_text.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

    def _build_audit_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        controls = ttk.LabelFrame(tab, text="Automated Hardware Audit")
        controls.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 6))

        ttk.Label(controls, text="Scan passes").grid(row=0, column=0, padx=4, pady=6, sticky="w")
        ttk.Entry(controls, textvariable=self.audit_scans_var, width=6).grid(row=0, column=1, padx=4, pady=6)

        ttk.Checkbutton(controls, text="Expect right hand", variable=self.audit_expect_right_var).grid(
            row=0, column=2, padx=8, pady=6
        )
        ttk.Checkbutton(controls, text="Expect left hand", variable=self.audit_expect_left_var).grid(
            row=0, column=3, padx=8, pady=6
        )

        ttk.Button(controls, text="Run Audit", command=self.run_automated_audit).grid(
            row=0, column=4, padx=6, pady=6
        )
        ttk.Label(controls, textvariable=self.audit_last_report_var).grid(
            row=0, column=5, padx=8, pady=6, sticky="w"
        )

        report_box = ttk.LabelFrame(tab, text="Audit Report")
        report_box.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        report_box.columnconfigure(0, weight=1)
        report_box.rowconfigure(0, weight=1)

        self.audit_text = tk.Text(report_box)
        self.audit_text.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

    def _bring_to_front(self) -> None:
        try:
            self.lift()
            self.focus_force()
            self.attributes("-topmost", True)
            self.after(300, lambda: self.attributes("-topmost", False))
        except Exception:
            pass

    def select_mode(self, mode: str) -> None:
        frame = self.tabs.get(mode)
        if frame is not None:
            self.notebook.select(frame)

    # ---------------- basic helpers ----------------

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_text.see(tk.END)
        print(f"[FULL-DASHBOARD {ts}] {msg}", flush=True)

    def clear_logs(self) -> None:
        self.log_text.delete("1.0", tk.END)

    def run_async(self, fn, *, on_success=None, on_error=None, show_error_dialog: bool = True) -> None:
        def safe_after(callback):
            if self._closing:
                return
            try:
                self.after(0, callback)
            except Exception:
                pass

        def worker():
            try:
                fn()
                if on_success:
                    safe_after(on_success)
            except Exception as exc:
                safe_after(lambda: self.log(f"ERROR: {exc}"))
                if on_error:
                    safe_after(lambda e=exc: on_error(e))
                if show_error_dialog:
                    safe_after(lambda: messagebox.showerror("Error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def get_controller(self) -> AHController:
        if self.controller is None or not self.controller.is_connected():
            raise SetupError("Not connected")
        return self.controller

    def is_connected(self) -> bool:
        return self.controller is not None and self.controller.is_connected()

    def ensure_connected_or_warn(self, title: str = "Connection") -> bool:
        if self.is_connected():
            return True
        messagebox.showwarning(title, "Connect first")
        return False

    # ---------------- serial detection / hotplug ----------------

    def refresh_ports(self, *, silent: bool) -> None:
        new_devices = {d.device: d for d in list_serial_devices()}
        old_ports = set(self.port_devices)
        new_ports = set(new_devices)

        added = sorted(new_ports - old_ports)
        removed = sorted(old_ports - new_ports)

        self.port_devices = new_devices
        port_list = sorted(new_ports)
        self.port_combo["values"] = port_list

        current = self.port_var.get().strip()
        if current and current not in new_ports:
            self.port_var.set(choose_best_port(new_devices.values(), preferred=""))
        elif not current and new_devices:
            default_port = str(self.config_data["serial"].get("port", ""))
            self.port_var.set(choose_best_port(new_devices.values(), preferred=default_port))

        self._render_ports_tree()

        if not silent:
            self.log(f"Detected ports: {port_list}")

        for port in added:
            d = new_devices[port]
            self.log(f"Hot-plug detected: {port} ({d.board_type})")

        for port in removed:
            self.log(f"Port removed: {port}")

        if removed and self.connected_port in removed and self.is_connected():
            self.log(f"Connected port removed ({self.connected_port}), disconnecting")
            self.disconnect_controller()

        if added and not self.is_connected() and self.auto_connect_var.get():
            candidates = auto_connect_candidates(new_devices[p] for p in added if p in new_devices)
            if candidates:
                chosen = choose_best_port(candidates, preferred="")
                self.port_var.set(chosen)
                self.log(f"Auto-connect trigger on new device: {chosen}")
                self.connect_current_port(show_error_dialog=False)
            else:
                self.log("No auto-connect candidate among newly added ports")

    def _render_ports_tree(self) -> None:
        for row in self.ports_tree.get_children():
            self.ports_tree.delete(row)

        for dev in sorted(self.port_devices.values(), key=lambda x: x.device):
            self.ports_tree.insert(
                "",
                tk.END,
                values=(
                    dev.device,
                    dev.board_type,
                    dev.vid_pid,
                    dev.description or dev.product or dev.manufacturer,
                ),
            )

    def _start_hotplug_loop(self) -> None:
        self._hotplug_tick()

    def _hotplug_tick(self) -> None:
        try:
            if self.auto_refresh_var.get():
                self.refresh_ports(silent=True)
            self._auto_probe_bus_if_needed()
        finally:
            self.hotplug_job = self.after(1200, self._hotplug_tick)

    def _auto_probe_bus_if_needed(self) -> None:
        if not self.auto_bus_probe_var.get():
            return
        if not self.is_connected():
            return
        if self.monitor_running:
            return
        if self.probe_inflight:
            return

        now = time.monotonic()
        if now - self.last_auto_bus_probe_ts < self.auto_bus_probe_interval_s:
            return

        self.last_auto_bus_probe_ts = now
        self.probe_current_port(show_error_dialog=False)

    def detect_and_connect_best(self) -> None:
        self.refresh_ports(silent=False)
        if not self.port_devices:
            messagebox.showwarning("Serial", "No serial port detected")
            return

        preferred = str(self.config_data["serial"].get("port", ""))
        candidates = auto_connect_candidates(self.port_devices.values())
        if not candidates:
            self.log("No hardware-like serial device found. Select port manually if needed.")
            messagebox.showwarning(
                "Serial",
                "No hardware-like serial device detected.\nConnect Waveshare/Arduino/ESP32 then retry.",
            )
            return

        best = choose_best_port(candidates, preferred=preferred)
        self.port_var.set(best)
        self.connect_current_port()

    def _snapshot_serial_devices(self) -> dict[str, SerialDeviceInfo]:
        return {d.device: d for d in list_serial_devices()}

    def _render_connection_audit_text(
        self,
        before: dict[str, SerialDeviceInfo],
        after: dict[str, SerialDeviceInfo],
    ) -> str:
        before_ports = sorted(before)
        after_ports = sorted(after)
        added = sorted(set(after_ports) - set(before_ports))
        removed = sorted(set(before_ports) - set(after_ports))

        lines: list[str] = []
        lines.append("Connection Audit")
        lines.append("=" * 24)
        lines.append(f"Before: {before_ports}")
        lines.append(f"After:  {after_ports}")
        lines.append("")

        if added:
            lines.append("Added ports:")
            for dev in added:
                info = after[dev]
                lines.append(f"- {dev} [{info.board_type}] {info.description}")
        else:
            lines.append("Added ports: none")

        if removed:
            lines.append("")
            lines.append("Removed ports:")
            for dev in removed:
                info = before[dev]
                lines.append(f"- {dev} [{info.board_type}] {info.description}")

        candidates_added = auto_connect_candidates(after[d] for d in added if d in after)
        candidates_all = auto_connect_candidates(after.values())
        lines.append("")
        if candidates_added:
            lines.append("Diagnosis: serial hardware detected on plug/replug.")
            lines.append("Suggested candidate(s):")
            for c in candidates_added:
                lines.append(f"- {c.device} [{c.board_type}]")
        elif candidates_all:
            lines.append("Diagnosis: no new serial port, but hardware-like port(s) already present.")
            lines.append("Suggested existing candidate(s):")
            for c in candidates_all:
                lines.append(f"- {c.device} [{c.board_type}]")
        else:
            lines.append("Diagnosis: no new serial hardware port detected.")
            lines.append("Checklist:")
            lines.append("1) Use a known DATA USB cable (not charge-only).")
            lines.append("2) Try another USB port/hub.")
            lines.append("3) Press EN (reset) after plugging ESP32.")
            lines.append("4) Install CP210x/CH34x driver if your board requires it.")
            lines.append("5) If board has no USB bridge, use external USB-UART.")

        return "\n".join(lines)

    def run_connection_audit(self) -> None:
        if self.connection_audit_running:
            self.log("Connection audit already running")
            return

        self.select_mode("connection")
        try:
            wait_s = float(self.connection_diag_wait_var.get().strip())
        except ValueError:
            messagebox.showwarning("Connection Audit", "Invalid wait value")
            return

        wait_s = max(2.0, min(wait_s, 30.0))
        self.connection_diag_wait_var.set(str(int(wait_s) if wait_s.is_integer() else wait_s))

        before = self._snapshot_serial_devices()
        self.connection_audit_running = True
        self.connection_diag_status_var.set("Connection audit: waiting for replug...")
        self.connection_diag_text.delete("1.0", tk.END)
        self.connection_diag_text.insert(
            tk.END,
            "Step 1/2: snapshot captured.\n"
            f"Now unplug/replug ESP32. Waiting {wait_s:.1f}s...\n",
        )
        self.log(f"Connection audit started (wait={wait_s:.1f}s)")
        self._start_connection_audit_countdown(wait_s)

        payload: dict[str, object] = {}

        def do_audit():
            time.sleep(wait_s)
            after = self._snapshot_serial_devices()
            text = self._render_connection_audit_text(before, after)
            added = sorted(set(after) - set(before))
            candidates_added = auto_connect_candidates(after[d] for d in added if d in after)
            candidates_all = auto_connect_candidates(after.values())
            candidates = candidates_added or candidates_all
            payload["after"] = after
            payload["text"] = text
            payload["candidates"] = candidates
            payload["candidate_source"] = "added" if candidates_added else ("existing" if candidates_all else "none")

        def on_success():
            self.connection_audit_running = False
            self._stop_connection_audit_countdown()
            self.refresh_ports(silent=False)
            text = str(payload.get("text", ""))
            candidates = payload.get("candidates", [])
            candidate_source = str(payload.get("candidate_source", "none"))

            self.connection_diag_text.delete("1.0", tk.END)
            self.connection_diag_text.insert(tk.END, text)

            if candidates:
                best = choose_best_port(candidates, preferred=str(self.config_data["serial"].get("port", "")))
                self.port_var.set(best)
                source_txt = "newly added" if candidate_source == "added" else "existing"
                self.connection_diag_status_var.set(
                    f"Connection audit: candidate found ({source_txt}) -> {best}"
                )
                self.log(f"Connection audit candidate found ({source_txt}): {best}")
                if self.auto_connect_var.get() and not self.is_connected():
                    self.connect_current_port(show_error_dialog=False)
            else:
                self.connection_diag_status_var.set("Connection audit: no ESP32 serial candidate found")
                self.log("Connection audit found no serial candidate")

        def on_error(_exc):
            self.connection_audit_running = False
            self._stop_connection_audit_countdown()
            self.connection_diag_status_var.set("Connection audit: failed")

        self.run_async(do_audit, on_success=on_success, on_error=on_error)

    def _start_connection_audit_countdown(self, wait_s: float) -> None:
        self._stop_connection_audit_countdown()
        end_ts = time.monotonic() + wait_s

        def tick():
            if not self.connection_audit_running:
                return
            remaining = max(0.0, end_ts - time.monotonic())
            self.connection_diag_status_var.set(
                f"Connection audit: waiting for replug... {remaining:0.1f}s"
            )
            if remaining <= 0:
                self.connection_audit_countdown_job = None
                return
            self.connection_audit_countdown_job = self.after(200, tick)

        tick()

    def _stop_connection_audit_countdown(self) -> None:
        if self.connection_audit_countdown_job is not None:
            self.after_cancel(self.connection_audit_countdown_job)
            self.connection_audit_countdown_job = None

    # ---------------- connect / probe ----------------

    def toggle_connection(self) -> None:
        if self.is_connected():
            self.disconnect_controller()
            return
        self.connect_current_port()

    def connect_current_port(self, show_error_dialog: bool = True) -> None:
        port = self.port_var.get().strip()
        if not port:
            if show_error_dialog:
                messagebox.showwarning("Port", "Select a serial port")
            return

        try:
            baud = int(self.baud_var.get().strip())
            timeout = float(self.timeout_var.get().strip())
        except ValueError:
            if show_error_dialog:
                messagebox.showwarning("Serial", "Invalid baud/timeout")
            return

        self.controller = AHController(serial_port=port, baudrate=baud, timeout=timeout)

        def do_connect():
            self.controller.connect()
            self.connected_port = port
            self.config_data["serial"]["port"] = port
            self.config_data["serial"]["baudrate"] = baud
            self.config_data["serial"]["timeout"] = timeout

        def on_success():
            board_type = self.port_devices.get(port).board_type if port in self.port_devices else "Unknown serial"
            self.status_var.set(f"Connected: {port} ({board_type})")
            self.interface_var.set(f"Interface: {board_type}")
            self.log(f"Connected to {port} @ {baud}, board type: {board_type}")
            self.probe_current_port(show_error_dialog=False)

        self.run_async(do_connect, on_success=on_success, show_error_dialog=show_error_dialog)

    def disconnect_controller(self) -> None:
        if self.controller:
            self.controller.disconnect()
        self.controller = None
        self.connected_port = ""
        self.status_var.set("Disconnected")
        self.interface_var.set("Interface: not probed")
        self.bus_var.set("Servo bus: unknown")
        self.log("Disconnected")

    def probe_current_port(self, show_error_dialog: bool = True) -> None:
        if not self.is_connected():
            if show_error_dialog:
                messagebox.showwarning("Probe", "Connect first")
            return
        if self.probe_inflight:
            return

        controller = self.get_controller()
        port = self.port_var.get().strip()
        board_type = self.port_devices.get(port).board_type if port in self.port_devices else "Unknown serial"
        scan_min = int(self.config_data["scan"]["min_id"])
        scan_max = int(self.config_data["scan"]["max_id"])

        def do_probe():
            self.probe_inflight = True
            self.last_scan_ids = controller.scan_ids(scan_min, scan_max)

        def on_success():
            self.probe_inflight = False
            self.scan_label_var.set(f"Found IDs: {self.last_scan_ids}")
            mode = self.describe_connection_mode(board_type=board_type, ids=self.last_scan_ids)
            self.interface_var.set(f"Interface: {board_type}")
            self.bus_var.set(f"Servo bus: {mode}")
            self.log(f"Probe result => IDs: {self.last_scan_ids} | mode: {mode}")

        def on_error_cleanup():
            self.probe_inflight = False

        def guarded_probe():
            try:
                do_probe()
            except Exception:
                self.after(0, on_error_cleanup)
                raise

        self.run_async(guarded_probe, on_success=on_success, show_error_dialog=show_error_dialog)

    @staticmethod
    def describe_connection_mode(board_type: str, ids: list[int]) -> str:
        has_bus = bool(ids)

        if has_bus and board_type in {"Waveshare", "USB-UART bridge", "USB CDC serial"}:
            return f"Feetech bus OK ({len(ids)} motors responsive)"

        if has_bus and board_type in {"Arduino", "Arduino-compatible", "ESP32"}:
            return f"Bridge mode possible ({len(ids)} motors responsive)"

        if (not has_bus) and board_type in {"Arduino", "Arduino-compatible", "ESP32"}:
            return "MCU serial detected, but no Feetech response (firmware/wiring/baud?)"

        if not has_bus:
            return "No Feetech response (check power + wiring + IDs + baudrate)"

        return f"Protocol reachable ({len(ids)} motors responsive)"

    def show_esp32_bridge_notes(self) -> None:
        messagebox.showinfo(
            "ESP32 bridge",
            (
                "Pour ESP32 -> ordinateur -> main:\n\n"
                "1) ESP32 doit faire un bridge série vers le bus servo TTL.\n"
                "2) Le protocole Feetech doit passer sans transformation.\n"
                "3) Alim servos 5V externe obligatoire.\n\n"
                "Si le firmware n'est pas passthrough, le scan IDs restera vide."
            ),
        )

    # ---------------- config / IDs ----------------

    def on_hand_change(self, _event=None) -> None:
        self.load_hand_fields(self.hand_var.get())

    def load_hand_fields(self, hand_name: str) -> None:
        ids = hand_expected_ids(self.config_data, hand_name)
        mids = hand_middle_positions(self.config_data, hand_name)
        for i in range(8):
            self.id_vars[i].set(str(ids[i]))
            self.mid_vars[i].set(str(mids[i]))

    def save_hand_fields(self) -> None:
        hand_name = self.hand_var.get()
        try:
            ids = [int(v.get().strip()) for v in self.id_vars]
            mids = [float(v.get().strip()) for v in self.mid_vars]
        except ValueError:
            messagebox.showwarning("Config", "Invalid ID or middle position value")
            return

        self.config_data["hands"][hand_name]["ids"] = ids
        self.config_data["hands"][hand_name]["middle_pos_deg"] = mids
        self.log(f"Updated {hand_name}: ids={ids}, middle={mids}")

    def save_global_config(self) -> None:
        self.save_hand_fields()
        self.apply_safety_fields(show_success=False)
        save_user_config(self.config_data)
        self.log("Saved config/user_config.json")

    def scan_ids(self) -> None:
        if not self.ensure_connected_or_warn("Scan"):
            return

        controller = self.get_controller()
        scan_min = int(self.config_data["scan"]["min_id"])
        scan_max = int(self.config_data["scan"]["max_id"])

        def do_scan():
            self.last_scan_ids = controller.scan_ids(scan_min, scan_max)

        def on_success():
            self.scan_label_var.set(f"Found IDs: {self.last_scan_ids}")
            self.log(f"Scan IDs => {self.last_scan_ids}")

        self.run_async(do_scan, on_success=on_success)

    def change_single_id(self) -> None:
        if not self.ensure_connected_or_warn("ID"):
            return

        controller = self.get_controller()
        try:
            old_id = int(self.old_id_var.get().strip())
            new_id = int(self.new_id_var.get().strip())
        except ValueError:
            messagebox.showwarning("ID", "Invalid old/new ID")
            return

        def do_change():
            controller.write_id_mapping({old_id: new_id})

        def on_success():
            self.log(f"Changed ID {old_id} -> {new_id}")
            self.probe_current_port(show_error_dialog=False)

        self.run_async(do_change, on_success=on_success)

    def auto_map_selected_hand(self) -> None:
        if not self.ensure_connected_or_warn("Auto-map"):
            return

        controller = self.get_controller()
        hand = self.hand_var.get()
        expected = hand_expected_ids(self.config_data, hand)

        if not self.last_scan_ids:
            messagebox.showinfo("Auto-map", "Scan IDs first")
            return

        mapping = self.propose_mapping(self.last_scan_ids, expected)
        if not mapping:
            messagebox.showwarning("Auto-map", "No mapping proposal available")
            return

        if not messagebox.askyesno("Auto-map", f"Apply mapping for {hand}?\n{mapping}"):
            return

        def do_map():
            controller.write_id_mapping(mapping)

        def on_success():
            self.log(f"Auto-map applied for {hand}: {mapping}")
            self.probe_current_port(show_error_dialog=False)

        self.run_async(do_map, on_success=on_success)

    @staticmethod
    def propose_mapping(found_ids: list[int], expected_ids: list[int]) -> dict[int, int]:
        found_sorted = sorted(found_ids)
        count = min(len(found_sorted), len(expected_ids))
        return {found_sorted[i]: expected_ids[i] for i in range(count) if found_sorted[i] != expected_ids[i]}

    # ---------------- safety + motions ----------------

    def _load_safety_fields(self) -> None:
        self.max_speed_var.set(str(self.config_data["safety"].get("max_speed", 5)))
        self.close_angle_var.set(str(self.config_data["safety"].get("close_angle_deg", 60)))
        self.open_angle_var.set(str(self.config_data["safety"].get("open_angle_deg", 30)))
        self.probe_interval_var.set(str(self.auto_bus_probe_interval_s))

    def apply_safety_fields(self, show_success: bool = True) -> None:
        try:
            max_speed = int(self.max_speed_var.get().strip())
            close_angle = float(self.close_angle_var.get().strip())
            open_angle = float(self.open_angle_var.get().strip())
        except ValueError:
            messagebox.showwarning("Safety", "Invalid safety values")
            return

        self.config_data["safety"]["max_speed"] = max(1, min(max_speed, 10))
        self.config_data["safety"]["close_angle_deg"] = max(10.0, min(close_angle, 120.0))
        self.config_data["safety"]["open_angle_deg"] = max(5.0, min(open_angle, 90.0))

        self._load_safety_fields()
        self.log(
            "Safety updated: "
            f"speed={self.config_data['safety']['max_speed']}, "
            f"close={self.config_data['safety']['close_angle_deg']}, "
            f"open={self.config_data['safety']['open_angle_deg']}"
        )
        if show_success:
            messagebox.showinfo("Safety", "Safety profile updated")

    def apply_probe_interval(self) -> None:
        try:
            interval = float(self.probe_interval_var.get().strip())
        except ValueError:
            messagebox.showwarning("Monitor", "Invalid interval")
            return

        self.auto_bus_probe_interval_s = max(1.0, min(interval, 60.0))
        self.probe_interval_var.set(str(self.auto_bus_probe_interval_s))
        self.log(f"Auto-probe interval set to {self.auto_bus_probe_interval_s}s")

    def _run_motion(self, label: str, fn) -> None:
        def wrapped():
            fn()

        self.run_async(wrapped, on_success=lambda: self.log(f"Motion: {label}"))

    def torque_free_hand(self) -> None:
        if not self.ensure_connected_or_warn("Calibration"):
            return
        controller = self.get_controller()
        hand = self.hand_var.get()
        ids = hand_expected_ids(self.config_data, hand)
        self._run_motion(f"torque free {hand}", lambda: controller.set_torque_many(ids, mode=3))

    def torque_on_hand(self) -> None:
        if not self.ensure_connected_or_warn("Calibration"):
            return
        controller = self.get_controller()
        hand = self.hand_var.get()
        ids = hand_expected_ids(self.config_data, hand)
        self._run_motion(f"torque on {hand}", lambda: controller.set_torque_many(ids, mode=1))

    def capture_middle_current(self) -> None:
        if not self.ensure_connected_or_warn("Calibration"):
            return

        controller = self.get_controller()
        hand = self.hand_var.get()
        ids = hand_expected_ids(self.config_data, hand)

        def do_capture():
            values = controller.read_many_deg(ids)
            mids = [round(values[m], 2) for m in ids]

            def update_ui():
                for i, mid in enumerate(mids):
                    self.mid_vars[i].set(str(mid))
                self.config_data["hands"][hand]["middle_pos_deg"] = mids
                self.log(f"Captured middle positions for {hand}: {mids}")

            self.after(0, update_ui)

        self.run_async(do_capture)

    def open_selected_hand(self) -> None:
        if not self.ensure_connected_or_warn("Run"):
            return
        self.apply_safety_fields(show_success=False)
        controller = self.get_controller()
        hand = self.hand_var.get()
        tester = SequentialHandTester(controller, self.config_data)
        self._run_motion(f"open {hand}", lambda: tester.open_hand(hand))

    def close_selected_hand(self) -> None:
        if not self.ensure_connected_or_warn("Run"):
            return
        self.apply_safety_fields(show_success=False)
        controller = self.get_controller()
        hand = self.hand_var.get()
        tester = SequentialHandTester(controller, self.config_data)
        self._run_motion(f"close {hand}", lambda: tester.close_hand(hand))

    def test_selected_hand(self) -> None:
        if not self.ensure_connected_or_warn("Run"):
            return
        self.apply_safety_fields(show_success=False)
        controller = self.get_controller()
        hand = self.hand_var.get()
        tester = SequentialHandTester(controller, self.config_data)
        self._run_motion(f"test {hand}", lambda: tester.test_hand(hand, cycles=1, pause=0.5))

    def test_sequential(self) -> None:
        if not self.ensure_connected_or_warn("Run"):
            return
        self.apply_safety_fields(show_success=False)
        controller = self.get_controller()
        tester = SequentialHandTester(controller, self.config_data)
        self._run_motion(
            "test right,left",
            lambda: tester.test_hands_sequential(["right", "left"], cycles=1, pause=0.5),
        )

    # ---------------- guided setup ----------------

    def run_guided_setup(self) -> None:
        self.select_mode("setup")
        self.save_hand_fields()
        self.apply_safety_fields(show_success=False)

        if not self.is_connected():
            self.detect_and_connect_best()
            self.log("Guided setup requested. If connection is still in progress, relaunch in 1s.")
            self.after(1200, self._run_guided_setup_if_connected)
            return

        self._run_guided_setup_if_connected()

    def _run_guided_setup_if_connected(self) -> None:
        if not self.is_connected():
            messagebox.showwarning("Guided Setup", "No active connection")
            return

        controller = self.get_controller()
        tester = SequentialHandTester(controller, self.config_data)

        self.log("Guided setup started")

        scan_min = int(self.config_data["scan"]["min_id"])
        scan_max = int(self.config_data["scan"]["max_id"])
        self.last_scan_ids = controller.scan_ids(scan_min, scan_max)
        self.scan_label_var.set(f"Found IDs: {self.last_scan_ids}")
        self.log(f"Guided setup scan: {self.last_scan_ids}")

        if not self.last_scan_ids:
            messagebox.showwarning(
                "Guided Setup",
                "Aucun servo répondu. Vérifie alim 5V externe, câblage TTL, baudrate et firmware bridge.",
            )
            return

        hands: list[str] = []
        if messagebox.askyesno("Guided Setup", "Main droite branchée sur ce bus ?"):
            hands.append("right")
        if messagebox.askyesno("Guided Setup", "Main gauche branchée sur ce bus ?"):
            hands.append("left")

        if not hands:
            hands = ["right"]
            self.log("No hand selected by user, fallback=right")

        for hand in hands:
            expected = hand_expected_ids(self.config_data, hand)
            missing = set(expected) - set(self.last_scan_ids)
            if not missing:
                self.log(f"{hand}: expected IDs already present")
                continue

            mapping = self.propose_mapping(self.last_scan_ids, expected)
            if not mapping:
                self.log(f"{hand}: no mapping proposal available")
                continue

            if messagebox.askyesno(
                "Guided Setup",
                f"{hand}: IDs attendus manquants {sorted(missing)}\nApply mapping?\n{mapping}",
            ):
                controller.write_id_mapping(mapping)
                time.sleep(0.4)
                self.last_scan_ids = controller.scan_ids(scan_min, scan_max)
                self.scan_label_var.set(f"Found IDs: {self.last_scan_ids}")
                self.log(f"{hand}: mapping applied => IDs now {self.last_scan_ids}")

        for hand in hands:
            if not messagebox.askyesno("Guided Setup", f"Calibrer middle positions pour '{hand}' maintenant ?"):
                continue

            ids = hand_expected_ids(self.config_data, hand)
            controller.set_torque_many(ids, mode=3)
            messagebox.showinfo(
                "Calibration",
                f"Place la main '{hand}' en position milieu mécanique puis clique OK.",
            )
            controller.set_torque_many(ids, mode=1)
            time.sleep(0.2)
            values = controller.read_many_deg(ids)
            mids = [round(values[m], 2) for m in ids]
            self.config_data["hands"][hand]["middle_pos_deg"] = mids
            self.log(f"{hand}: new middle positions {mids}")

            if hand == self.hand_var.get():
                for i, v in enumerate(mids):
                    self.mid_vars[i].set(str(v))

        for hand in hands:
            validated = False
            for attempt in range(1, 4):
                tester.test_hand(hand, cycles=1, pause=0.5)
                ok = messagebox.askyesno("Validation", f"{hand}: ça marche correctement ? (tentative {attempt}/3)")
                if ok:
                    validated = True
                    self.log(f"{hand}: validation OK")
                    break

                self.reduce_safety_profile()
                self.log(f"{hand}: validation NOK, safety profile reduced")

            if not validated:
                messagebox.showwarning(
                    "Validation",
                    f"{hand}: toujours instable après 3 tentatives. Vérifie mécanique/câblage/alimentation.",
                )

        save_user_config(self.config_data)
        self.log("Guided setup completed and saved")
        messagebox.showinfo("Guided Setup", "Terminé. Configuration sauvegardée.")

    def reduce_safety_profile(self) -> None:
        self.config_data["safety"]["max_speed"] = max(2, int(self.config_data["safety"]["max_speed"]) - 1)
        self.config_data["safety"]["close_angle_deg"] = max(
            35, float(self.config_data["safety"]["close_angle_deg"]) - 10
        )
        self.config_data["safety"]["open_angle_deg"] = max(
            15, float(self.config_data["safety"]["open_angle_deg"]) - 5
        )
        self._load_safety_fields()

    def _selected_audit_hands(self) -> list[str]:
        hands: list[str] = []
        if self.audit_expect_right_var.get():
            hands.append("right")
        if self.audit_expect_left_var.get():
            hands.append("left")
        return hands or ["right", "left"]

    def run_automated_audit(self) -> None:
        if not self.ensure_connected_or_warn("Audit"):
            return

        try:
            scans = int(self.audit_scans_var.get().strip())
        except ValueError:
            messagebox.showwarning("Audit", "Invalid scan passes value")
            return

        scans = max(1, min(scans, 10))
        self.audit_scans_var.set(str(scans))
        expected_hands = self._selected_audit_hands()

        controller = self.get_controller()
        payload: dict[str, object] = {}

        self.log(f"Audit started: scans={scans}, expected_hands={expected_hands}")
        self.select_mode("audit")

        def do_audit():
            report = run_hardware_audit(
                controller,
                self.config_data,
                expected_hands=expected_hands,
                scans=scans,
            )
            text = render_audit_report(report)
            path = save_audit_report(report)
            payload["report"] = report
            payload["text"] = text
            payload["path"] = str(path)

        def on_success():
            text = str(payload.get("text", ""))
            path = str(payload.get("path", ""))
            report = payload.get("report", {})
            issues = []
            if isinstance(report, dict):
                issues = report.get("results", {}).get("issues", [])

            self.audit_text.delete("1.0", tk.END)
            self.audit_text.insert(tk.END, text)
            self.audit_last_report_var.set(f"Last report: {path}")
            self.log(f"Audit completed: report={path}, issues={len(issues)}")

            if any(isinstance(x, dict) and x.get("level") == "critical" for x in issues):
                messagebox.showwarning(
                    "Audit",
                    f"Audit completed with CRITICAL findings.\\nReport: {path}",
                )
            else:
                messagebox.showinfo("Audit", f"Audit completed.\\nReport: {path}")

        self.run_async(do_audit, on_success=on_success)

    # ---------------- monitor ----------------

    def start_monitor(self) -> None:
        if self.monitor_running:
            return
        self.select_mode("monitor")
        self.monitor_running = True
        self.log("Monitor started")
        self._poll_monitor()

    def stop_monitor(self) -> None:
        self.monitor_running = False
        if self.monitor_job is not None:
            self.after_cancel(self.monitor_job)
            self.monitor_job = None
        self.log("Monitor stopped")

    def _poll_monitor(self) -> None:
        if not self.monitor_running:
            return

        if not self.is_connected():
            self.monitor_text.delete("1.0", tk.END)
            self.monitor_text.insert(tk.END, "Disconnected")
            self.monitor_job = self.after(700, self._poll_monitor)
            return

        try:
            controller = self.get_controller()
            hand = self.hand_var.get()
            ids = hand_expected_ids(self.config_data, hand)
            values: dict[int, float | None] = {}
            for motor_id in ids:
                try:
                    values[motor_id] = controller.read_motor_deg(motor_id)
                except Exception:
                    values[motor_id] = None

            lines = [f"{hand} monitor", "-" * 28]
            for motor_id in ids:
                v = values[motor_id]
                lines.append(f"ID {motor_id:>2}: {'N/A' if v is None else f'{v:8.2f} deg'}")

            if self.last_scan_ids:
                lines.append("")
                lines.append(f"Last detected IDs: {self.last_scan_ids}")

            self.monitor_text.delete("1.0", tk.END)
            self.monitor_text.insert(tk.END, "\n".join(lines))
        except Exception as exc:
            self.monitor_text.delete("1.0", tk.END)
            self.monitor_text.insert(tk.END, f"Monitor error: {exc}")

        self.monitor_job = self.after(700, self._poll_monitor)

    # ---------------- teardown ----------------

    def request_exit(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.log("Shutting down GUI")
        try:
            self.quit()
        except Exception:
            pass
        self.destroy()

    def destroy(self) -> None:
        self.connection_audit_running = False
        self._stop_connection_audit_countdown()
        if self.hotplug_job is not None:
            self.after_cancel(self.hotplug_job)
            self.hotplug_job = None
        if self.monitor_job is not None:
            self.after_cancel(self.monitor_job)
            self.monitor_job = None
        super().destroy()


def _install_signal_handlers(app: SetupGUI) -> None:
    def _handler(signum, _frame):
        signame = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
        print(f"[FULL-DASHBOARD] Received {signame}, closing GUI...", flush=True)
        try:
            app.request_exit()
        except Exception:
            pass

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def _run_event_loop(app: SetupGUI) -> None:
    # Tight loop for responsive click handling + reliable Ctrl+C signal processing.
    while True:
        if getattr(app, "_closing", False):
            break
        try:
            app.update()
        except tk.TclError:
            break
        time.sleep(0.005)


def main() -> int:
    print("[FULL-DASHBOARD] Launching setup GUI...", flush=True)
    app = SetupGUI()
    _install_signal_handlers(app)
    print("[FULL-DASHBOARD] GUI started. If no window appears, check another desktop/space.", flush=True)
    _run_event_loop(app)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
