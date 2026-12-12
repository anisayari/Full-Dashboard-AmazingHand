export type HandName = 'right' | 'left';
export type HandProfile = 'left' | 'right' | 'both' | 'unknown';
export type HandProfileSource = 'configured' | 'device' | 'unknown';

export interface PortInfo {
  device: string;
  board_type: string;
  vid_pid: string;
  description: string;
  manufacturer: string;
  product: string;
}

export interface PortsResponse {
  ports: PortInfo[];
}

export interface HandConfig {
  hand: HandName;
  ids: number[];
  middle_pos_deg: number[];
  motor_direction?: number[];
}

export interface StateResponse {
  connected: boolean;
  connected_port: string;
  connected_board_type: string;
  last_probe_ids: number[];
  serial_defaults: {
    port: string;
    baudrate: number;
    timeout: number;
  };
  config: Record<string, unknown>;
}

export interface ArduinoHandProfileResponse {
  connected: boolean;
  simulation: boolean;
  transport: 'serial' | 'tcp';
  target: string;
  handProfile: HandProfile;
  handProfileSource: HandProfileSource;
  motorCount: number | null;
  warning?: string | null;
}

export interface Esp32Device {
  id: string;
  label: string;
  portPath: string;
  connected: boolean;
  simulation: boolean;
  handProfile: HandProfile;
  handProfileSource: HandProfileSource;
  hands?: HandName[];
  handCount?: number;
  motorCount: number | null;
  role: 'active_bridge' | 'detected_port';
  transport?: 'serial' | 'tcp';
  target?: string;
}

export interface ArduinoDevicesSummary {
  esp32Count: number;
  handCapabilities: number;
  leftHands: number;
  rightHands: number;
  bothCapableEsp32: number;
}

export interface ArduinoDevicesResponse {
  data: Esp32Device[];
  warning: string | null;
  summary?: ArduinoDevicesSummary;
}

export interface ArduinoExecuteActionResponse {
  ok: boolean;
  action: string;
  response?: string;
  handProfile: HandProfile;
  handProfileSource: HandProfileSource;
  motorCount: number | null;
  angle?: number;
}

export interface SafetyConfig {
  max_speed: number;
  close_angle_deg: number;
  open_angle_deg: number;
}

export interface MotorPosition {
  id: number;
  deg: number;
}

export interface HandPositionsResponse {
  hand: HandName;
  positions: MotorPosition[];
  failed_ids?: number[];
  warning?: string;
  partial?: boolean;
}

export interface BridgeDiagnosisTest {
  baudrate: number;
  status: string;
  ids: number[];
  elapsed_ms: number;
  error?: string;
}

export interface BridgeDiagnosisCheck {
  key: string;
  status: 'pass' | 'warn' | 'fail';
  detail: string;
}

export interface BridgeDiagnosisReport {
  timestamp: number;
  summary: string;
  port: string;
  board_type: string;
  scan_range: [number, number];
  baudrates_tested: number[];
  working_baudrate: number | null;
  detected_ids: number[];
  open_ok_any: boolean;
  auto_connected: boolean;
  restore_notes: string[];
  tests: BridgeDiagnosisTest[];
  checklist: BridgeDiagnosisCheck[];
  next_actions: string[];
}

export interface Esp32FlashCheck {
  installed: boolean;
  arduino_cli: string;
  version: string;
  sketch_dir: string;
  esp32_core_installed?: boolean;
  message?: string;
}

export interface Esp32FlashStep {
  cmd: string[];
  returncode: number;
  stdout: string;
  stderr: string;
  port?: string;
  upload_speed?: number;
}

export interface Esp32FlashResult {
  ok: boolean;
  fqbn: string;
  port: string;
  extra_flags: string;
  auto_bus_flags?: string;
  resolved_extra_flags?: string;
  wifi?: {
    ssid: string;
    password: string;
    tcp_port: number;
  };
  compile: Esp32FlashStep;
  upload: Esp32FlashStep | null;
  upload_attempts?: Esp32FlashStep[];
  attempted_ports?: string[];
  hints?: string[];
  message: string;
}

export interface Esp32FirmwareWifiConfig {
  ssid: string;
  password: string;
  tcp_port: number;
  device_host: string;
}

export interface DebugBackendLogTailResponse {
  path: string;
  run_dir: string;
  lines: string[];
}

export interface ToolStatus {
  installed: boolean;
  path: string;
  version: string;
}

export interface PreflightReport {
  ok: boolean;
  required_ok: boolean;
  python_modules: Record<string, boolean>;
  tools: {
    node: ToolStatus;
    npm: ToolStatus;
    arduino_cli: ToolStatus;
    esp32_core_installed: boolean;
  };
  messages: string[];
  suggestions: string[];
}

export type PianoFingerName = 'index' | 'middle' | 'ring';

export interface GeminiPianoPlanStep {
  key: string;
  hand: HandName;
  finger: PianoFingerName;
  duration_ms: number;
}

export interface GeminiPianoPlan {
  title: string;
  summary: string;
  tempo_bpm: number;
  spoken_text: string;
  steps: GeminiPianoPlanStep[];
}

export interface GeminiPianoComposeResponse {
  ok: boolean;
  plan: GeminiPianoPlan;
  audio_base64?: string | null;
  audio_mime?: string | null;
  model: string;
  tts_model?: string | null;
  voice_name?: string | null;
  fixed_notes_by_hand?: Record<HandName, Record<PianoFingerName, string>>;
}

export interface GeminiPianoLiveTokenResponse {
  ok: boolean;
  token: string;
  model: string;
  voice_name?: string | null;
  fixed_notes_by_hand: Record<HandName, Record<PianoFingerName, string>>;
  system_instruction: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const body = await response.text();
    let message = `HTTP ${response.status}`;
    try {
      const detail = JSON.parse(body)?.detail;
      if (typeof detail === 'string' && detail) message = detail;
      else if (Array.isArray(detail)) message = detail.map((item) => item?.msg).filter(Boolean).join(', ') || message;
    } catch {
      if (body && response.headers.get('content-type')?.includes('text/plain')) message = body;
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export function apiGet<T>(path: string): Promise<T> {
  return request<T>(path);
}

export function apiPost<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

export function apiPut<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}
