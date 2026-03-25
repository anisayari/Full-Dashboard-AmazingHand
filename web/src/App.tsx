import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  apiGet,
  apiPost,
  apiPut,
  type ArduinoExecuteActionResponse,
  type ArduinoDevicesResponse,
  type ArduinoDevicesSummary,
  type ArduinoHandProfileResponse,
  type BridgeDiagnosisReport,
  type DebugBackendLogTailResponse,
  type Esp32FlashCheck,
  type Esp32FirmwareWifiConfig,
  type Esp32FlashResult,
  type Esp32Device,
  type HandConfig,
  type HandProfile,
  type HandPositionsResponse,
  type HandName,
  type PreflightReport,
  type PortsResponse,
  type PortInfo,
  type SafetyConfig,
  type StateResponse,
} from './api';
import AIPianoPanel from './AIPianoPanel';
import AIHandTrainingPanel from './AIHandTrainingPanel';
import HandThreeView, { type FingerState } from './HandThreeView';
import type { NormalizedFingerCommand } from './handPoseModel';
import MediaPipeDualTeleop from './MediaPipeDualTeleop';
import MediaPipeTeleop from './MediaPipeTeleop';

const MODES = ['Setup', 'Calibration', '3D Control', 'IA Piano', 'Entrainement IA mouvement main', 'Diagnostics'] as const;
type Mode = (typeof MODES)[number];
const THREE_FINGER_LABELS = [
  { finger: 1, name: 'Index' },
  { finger: 2, name: 'Middle' },
  { finger: 3, name: 'Ring' },
  { finger: 4, name: 'Thumb' },
] as const;
const MOTOR_SLOT_LABELS = [
  'Finger 1 (Index) - Motor 1',
  'Finger 1 (Index) - Motor 2',
  'Finger 2 (Middle) - Motor 1',
  'Finger 2 (Middle) - Motor 2',
  'Finger 3 (Ring) - Motor 1',
  'Finger 3 (Ring) - Motor 2',
  'Finger 4 (Thumb) - Motor 1',
  'Finger 4 (Thumb) - Motor 2',
] as const;
const MOTOR_SLOT_SHORT_LABELS = ['F1-M1', 'F1-M2', 'F2-M1', 'F2-M2', 'F3-M1', 'F3-M2', 'F4-M1', 'F4-M2'] as const;
const DEFAULT_MOTOR_DIRECTIONS = [1, 1, 1, 1, 1, 1, 1, 1] as const;

type BusyMap = Record<string, boolean>;
type ThreeMotorControlMode = 'pair' | 'individual';
const MOTOR_DEG_LIMIT = 180;
const MOTOR_HARDWARE_LIMIT_DEG = 150;
const SIDE_DEG_LIMIT = 120;
const SIDE_PRESET_DEG = 90;
const TRAINING_SIDE_PRESET_DEG = 120;
const DASHBOARD_SIMPLE_MODE_KEY = 'dashboardSimpleMode';
const AUTO_HAND_SWITCH_STREAK = 2;
const AUTO_HAND_MIN_SWITCH_INTERVAL_MS = 1200;
const AUTO_HAND_MANUAL_LOCK_MS = 4000;
const AUTO_HAND_CONFIDENT_GAP = 2;
const TRAINING_LATERAL_PRESETS: Record<HandName, Partial<Record<number, { left: [number, number]; right: [number, number] }>>> = {
  right: {
    0: { left: [-60, 0], right: [4, 90] },
    1: { left: [-15, 65], right: [-65, 15] },
    2: { left: [0, 70], right: [-90, -4] },
    3: { left: [-90, -4], right: [5, -75] },
  },
  left: {
    0: { left: [90, 0], right: [0, -60] },
    1: { left: [15, -65], right: [65, -15] },
    2: { left: [70, 0], right: [4, -90] },
    3: { left: [75, -5], right: [-4, 90] },
  },
};

interface HandDraft {
  idsText: string;
  middleText: string;
}

interface SafetyDraft {
  max_speed: string;
  close_angle_deg: string;
  open_angle_deg: string;
}

interface ReportMeta {
  name: string;
  path: string;
  size: number;
  mtime: number;
}

interface IdChangeResponse {
  ok: boolean;
  old_id: number;
  new_id: number;
  old_alive: boolean;
  new_alive: boolean;
  warning?: string;
}

function readDashboardSimpleModeDefault(): boolean {
  if (typeof window === 'undefined') {
    return true;
  }
  const raw = window.localStorage.getItem(DASHBOARD_SIMPLE_MODE_KEY);
  if (raw === null) {
    return true;
  }
  return raw !== 'false';
}

function profileLabel(profile: HandProfile): string {
  if (profile === 'left') {
    return 'Main gauche';
  }
  if (profile === 'right') {
    return 'Main droite';
  }
  if (profile === 'both') {
    return 'Deux mains';
  }
  return 'Profil moteur inconnu';
}

function profileSourceLabel(source: string): string {
  if (source === 'device') {
    return 'Auto';
  }
  if (source === 'configured') {
    return 'Config';
  }
  return 'N/A';
}

function deviceModeLabel(device: Esp32Device): string {
  if (device.simulation) {
    return 'Simulation';
  }
  if (device.transport === 'tcp') {
    return 'Wi-Fi';
  }
  return 'USB';
}

function normalizeDeviceTarget(device: Esp32Device): string {
  return String(device.target || device.portPath || '').trim();
}

function rankEsp32DeviceForRouting(device: Esp32Device): number {
  let rank = 0;
  if (!device.connected) {
    rank += 100;
  }
  if (device.role !== 'active_bridge') {
    rank += 10;
  }
  if (device.transport === 'tcp') {
    rank += 1;
  }
  return rank;
}

function inferAutoHandPortsFromDevices(devices: Esp32Device[]): Record<HandName, string> {
  const sorted = [...devices]
    .filter((device) => Boolean(normalizeDeviceTarget(device)))
    .sort((a, b) => rankEsp32DeviceForRouting(a) - rankEsp32DeviceForRouting(b));

  const uniqueTargets = Array.from(new Set(sorted.map((device) => normalizeDeviceTarget(device)).filter(Boolean)));
  const pickByHand = (hand: HandName): string => {
    const match = sorted.find((device) => (device.hands ?? []).includes(hand));
    return match ? normalizeDeviceTarget(match) : '';
  };

  const autoPorts: Record<HandName, string> = {
    right: pickByHand('right'),
    left: pickByHand('left'),
  };

  // Topology fallback for ambiguous discovery:
  // if we have at least 2 unique ESP32 targets but only one side is identified,
  // assign the missing side to another available target so split routing stays possible.
  if (uniqueTargets.length >= 2) {
    const used = new Set<string>();
    if (autoPorts.right) {
      used.add(autoPorts.right);
    }
    if (autoPorts.left) {
      used.add(autoPorts.left);
    }
    const unusedTargets = uniqueTargets.filter((target) => !used.has(target));
    if (!autoPorts.right && unusedTargets.length > 0) {
      autoPorts.right = unusedTargets.shift() ?? '';
    }
    if (!autoPorts.left && unusedTargets.length > 0) {
      autoPorts.left = unusedTargets.shift() ?? '';
    }
  }

  return autoPorts;
}

function handDisplayLabel(hand: HandName): string {
  return hand === 'left' ? 'Main gauche' : 'Main droite';
}

function deviceStatusLabel(device: Esp32Device, routedHands: HandName[] = []): string {
  if (device.connected && routedHands.length >= 2) {
    return 'Actif (G+D)';
  }
  if (device.connected && routedHands.length === 1) {
    return routedHands[0] === 'left' ? 'Actif (G)' : 'Actif (D)';
  }
  if (device.role === 'active_bridge' && device.connected) {
    return 'Actif';
  }
  if (device.role === 'active_bridge') {
    return 'Bridge';
  }
  if (!device.connected) {
    return 'Hors ligne';
  }
  return 'Detecte';
}

function handsLabel(device: Esp32Device): string {
  const hands = device.hands ?? [];
  if (hands.length >= 2) {
    return 'Main gauche + main droite';
  }
  if (hands[0] === 'left') {
    return 'Main gauche';
  }
  if (hands[0] === 'right') {
    return 'Main droite';
  }
  return 'Mains inconnues';
}

function defaultFingerStates(): FingerState[] {
  return ['middle', 'middle', 'middle', 'middle'];
}

function nowTag(): string {
  return new Date().toLocaleTimeString();
}

function isSetupControllerCandidate(boardType: string): boolean {
  const t = String(boardType || '').trim().toLowerCase();
  if (!t) {
    return false;
  }
  return t.includes('esp32') || t.includes('usb-uart bridge') || t.includes('usb cdc serial') || t.includes('arduino');
}

function intersectionCount(a: number[], b: number[]): number {
  const setA = new Set(a.filter((x) => Number.isFinite(x)));
  let count = 0;
  for (const item of b) {
    if (setA.has(item)) {
      count += 1;
    }
  }
  return count;
}

function inferHandFromDetectedIds(
  detectedIds: number[],
  rightExpectedIds: number[],
  leftExpectedIds: number[]
): { hand: HandName | null; scoreRight: number; scoreLeft: number } {
  const ids = Array.from(new Set(detectedIds.map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0)));
  const rightExpected = Array.from(new Set(rightExpectedIds.map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0)));
  const leftExpected = Array.from(new Set(leftExpectedIds.map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0)));

  const rightSet = new Set(rightExpected);
  const leftSet = new Set(leftExpected);

  const scoreRight = ids.filter((id) => rightSet.has(id)).length;
  const scoreLeft = ids.filter((id) => leftSet.has(id)).length;
  const rightOnly = ids.filter((id) => rightSet.has(id) && !leftSet.has(id)).length;
  const leftOnly = ids.filter((id) => leftSet.has(id) && !rightSet.has(id)).length;

  // Auto-detection from detected IDs:
  // prefer explicit one-side-only hits, then dominant score.
  if (rightOnly >= 1 && leftOnly === 0) {
    return { hand: 'right', scoreRight, scoreLeft };
  }
  if (leftOnly >= 1 && rightOnly === 0) {
    return { hand: 'left', scoreRight, scoreLeft };
  }
  if (scoreRight > scoreLeft && scoreRight > 0) {
    return { hand: 'right', scoreRight, scoreLeft };
  }
  if (scoreLeft > scoreRight && scoreLeft > 0) {
    return { hand: 'left', scoreRight, scoreLeft };
  }

  return { hand: null, scoreRight, scoreLeft };
}

function asRecord(value: unknown): Record<string, unknown> {
  if (value && typeof value === 'object') {
    return value as Record<string, unknown>;
  }
  return {};
}

function toNumberArray(value: unknown): number[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value
    .map((x) => Number(x))
    .filter((n) => Number.isFinite(n));
}

function normalizeMotorDirections(value: unknown): number[] {
  const raw = toNumberArray(value)
    .slice(0, 8)
    .map((x) => (x >= 0 ? 1 : -1));

  while (raw.length < 8) {
    raw.push(DEFAULT_MOTOR_DIRECTIONS[raw.length]);
  }
  return raw;
}

function handFromUnknown(hand: HandName, input: unknown): HandConfig {
  const rec = asRecord(input);
  return {
    hand,
    ids: toNumberArray(rec.ids),
    middle_pos_deg: toNumberArray(rec.middle_pos_deg),
    motor_direction: normalizeMotorDirections(rec.motor_direction),
  };
}

function numbersToText(values: number[]): string {
  return values.join(', ');
}

function parseList(raw: string, expected: number, kind: 'int' | 'float'): number[] {
  const tokens = raw
    .split(/[,;\s]+/)
    .map((x) => x.trim())
    .filter(Boolean);

  if (tokens.length !== expected) {
    throw new Error(`Expected ${expected} values, got ${tokens.length}`);
  }

  const parsed = tokens.map((token) => {
    const value = kind === 'int' ? Number.parseInt(token, 10) : Number.parseFloat(token);
    if (!Number.isFinite(value)) {
      throw new Error(`Invalid number: ${token}`);
    }
    return value;
  });

  return parsed;
}

function parseListWithFallback(raw: string, expected: number, kind: 'int' | 'float', fallback: number[]): number[] {
  try {
    return parseList(raw, expected, kind);
  } catch {
    const out = [...fallback].map((x) => Number(x) || 0).slice(0, expected);
    while (out.length < expected) {
      out.push(0);
    }
    return out;
  }
}

function parseBaudrateList(raw: string): number[] {
  const tokens = raw
    .split(/[,;\s]+/)
    .map((x) => x.trim())
    .filter(Boolean);

  const out: number[] = [];
  for (const token of tokens) {
    const value = Number.parseInt(token, 10);
    if (!Number.isFinite(value)) {
      continue;
    }
    if (value < 9600 || value > 2_000_000) {
      continue;
    }
    if (!out.includes(value)) {
      out.push(value);
    }
  }

  if (out.length === 0) {
    return [1_000_000, 115_200, 500_000];
  }
  return out.slice(0, 6);
}

function parseIdListLoose(raw: string): number[] {
  const tokens = raw
    .split(/[,;\s]+/)
    .map((x) => x.trim())
    .filter(Boolean);

  const out: number[] = [];
  for (const token of tokens) {
    const value = Number.parseInt(token, 10);
    if (!Number.isFinite(value)) {
      continue;
    }
    if (value < 1 || value > 253) {
      continue;
    }
    if (!out.includes(value)) {
      out.push(value);
    }
  }
  return out;
}

function emptyIdSlots(): string[] {
  return ['', '', '', '', '', '', '', ''];
}

function emptyCalibrationProgress(): boolean[] {
  return [false, false, false, false, false, false, false, false];
}

function buildDefaultHand(hand: HandName): HandConfig {
  return {
    hand,
    ids: [],
    middle_pos_deg: [],
    motor_direction: [...DEFAULT_MOTOR_DIRECTIONS],
  };
}

function clampMotorDeg(value: number): number {
  return Math.max(-MOTOR_DEG_LIMIT, Math.min(MOTOR_DEG_LIMIT, value));
}

function clampHardwareDeg(value: number): number {
  return Math.max(-MOTOR_HARDWARE_LIMIT_DEG, Math.min(MOTOR_HARDWARE_LIMIT_DEG, value));
}

function clampSideDeg(value: number): number {
  return Math.max(-SIDE_DEG_LIMIT, Math.min(SIDE_DEG_LIMIT, value));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function closeDegFromNormalizedPose(value: number, openDeg: number, closeDeg: number): number {
  const clamped = Math.max(0, Math.min(1, Number(value) || 0));
  if (clamped <= 0.5) {
    return clampMotorDeg(lerp(openDeg, 0, clamped / 0.5));
  }
  return clampMotorDeg(lerp(0, closeDeg, (clamped - 0.5) / 0.5));
}

function fingerStateFromCloseDeg(value: number, openDeg: number, closeDeg: number): FingerState {
  const current = clampMotorDeg(value);
  const candidates: Array<{ state: FingerState; target: number }> = [
    { state: 'open', target: openDeg },
    { state: 'middle', target: 0 },
    { state: 'close', target: closeDeg },
  ];

  let bestState: FingerState = 'middle';
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const candidate of candidates) {
    const distance = Math.abs(current - candidate.target);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestState = candidate.state;
    }
  }
  return bestState;
}

function closeSignForPair(hand: HandName, pairIndex: number): number {
  // Local setup rule used by the sequential hardware tester:
  // left hand closes in the opposite close direction for index/middle/ring,
  // while the left thumb keeps the standard direction.
  if (hand === 'left') {
    return pairIndex === 3 ? 1 : -1;
  }
  return 1;
}

function sideScaleForPair(pairIndex: number): number {
  if (pairIndex === 1) {
    return 0;
  }
  return 0.52;
}

function sideSignForPair(hand: HandName, pairIndex: number): number {
  if (pairIndex === 1) {
    return 0;
  }
  if (pairIndex === 0) {
    return hand === 'right' ? 1 : -1;
  }
  return hand === 'right' ? -1 : 1;
}

function directionForSlot(handCfg: HandConfig | undefined, slot: number): number {
  const dirs = normalizeMotorDirections(handCfg?.motor_direction);
  return dirs[Math.max(0, Math.min(7, slot))] >= 0 ? 1 : -1;
}

function pairTargetsFromCloseSide(
  handCfg: HandConfig | undefined,
  pairIndex: number,
  closeDeg: number,
  sideDeg: number,
  openAngleDeg = 35,
  closeAngleDeg = 180
): { targetA: number; targetB: number; cmdA: number; cmdB: number } {
  const cfg = handCfg ?? buildDefaultHand('right');
  const base = pairIndex * 2;
  const mids = toNumberArray(cfg.middle_pos_deg);
  const midA = Number.isFinite(Number(mids[base])) ? Number(mids[base]) : 0;
  const midB = Number.isFinite(Number(mids[base + 1])) ? Number(mids[base + 1]) : 0;
  const dirA = directionForSlot(cfg, base);
  const dirB = directionForSlot(cfg, base + 1);
  const closeSign = closeSignForPair(cfg.hand, pairIndex);
  const sideSign = sideSignForPair(cfg.hand, pairIndex);
  const sideScale = sideScaleForPair(pairIndex);
  const close = clampMotorDeg(closeDeg) * closeSign;
  const side = clampSideDeg(sideDeg) * sideSign * sideScale;

  const openAngle = Math.abs(openAngleDeg);
  const closeAngle = Math.abs(closeAngleDeg);

  const openCmdA = -openAngle * closeSign;
  const closeCmdA = closeAngle * closeSign;
  const loA = Math.min(openCmdA, closeCmdA);
  const hiA = Math.max(openCmdA, closeCmdA);

  const openCmdB = openAngle * closeSign;
  const closeCmdB = -closeAngle * closeSign;
  const loB = Math.min(openCmdB, closeCmdB);
  const hiB = Math.max(openCmdB, closeCmdB);

  const cmdA = Math.max(loA, Math.min(hiA, close + side));
  const cmdB = Math.max(loB, Math.min(hiB, -close + side));

  return {
    targetA: clampHardwareDeg(midA + dirA * cmdA),
    targetB: clampHardwareDeg(midB + dirB * cmdB),
    cmdA: clampMotorDeg(cmdA),
    cmdB: clampMotorDeg(cmdB),
  };
}

function closeSideFromPairTargets(
  handCfg: HandConfig | undefined,
  pairIndex: number,
  targetA: number,
  targetB: number
): { close: number; side: number } {
  const cfg = handCfg ?? buildDefaultHand('right');
  const base = pairIndex * 2;
  const mids = toNumberArray(cfg.middle_pos_deg);
  const midA = Number.isFinite(Number(mids[base])) ? Number(mids[base]) : 0;
  const midB = Number.isFinite(Number(mids[base + 1])) ? Number(mids[base + 1]) : 0;
  const dirA = directionForSlot(cfg, base);
  const dirB = directionForSlot(cfg, base + 1);
  const closeSign = closeSignForPair(cfg.hand, pairIndex);
  const sideSign = sideSignForPair(cfg.hand, pairIndex);
  const sideScale = sideScaleForPair(pairIndex);

  const qA = clampMotorDeg((targetA - midA) * dirA);
  const qB = clampMotorDeg((targetB - midB) * dirB);
  const sideRaw = clampSideDeg((qA + qB) * 0.5);
  return {
    close: clampMotorDeg(((qA - qB) * 0.5) / closeSign),
    side: sideScale > 1e-6 && Math.abs(sideSign) > 1e-6
      ? clampSideDeg(sideRaw / (sideSign * sideScale))
      : 0,
  };
}

function motorLogicalFromHardware(handCfg: HandConfig | undefined, slot: number, hardwareDeg: number): number {
  const mids = toNumberArray(handCfg?.middle_pos_deg);
  const mid = Number.isFinite(Number(mids[slot])) ? Number(mids[slot]) : 0;
  const dir = directionForSlot(handCfg, slot);
  return clampMotorDeg((hardwareDeg - mid) * dir);
}

function motorHardwareFromLogical(handCfg: HandConfig | undefined, slot: number, logicalDeg: number): number {
  const mids = toNumberArray(handCfg?.middle_pos_deg);
  const mid = Number.isFinite(Number(mids[slot])) ? Number(mids[slot]) : 0;
  const dir = directionForSlot(handCfg, slot);
  return clampHardwareDeg(mid + dir * logicalDeg);
}

function pairTargetsFromCommands(
  handCfg: HandConfig | undefined,
  pairIndex: number,
  cmdA: number,
  cmdB: number
): { targetA: number; targetB: number; cmdA: number; cmdB: number } {
  const cfg = handCfg ?? buildDefaultHand('right');
  const base = pairIndex * 2;
  const mids = toNumberArray(cfg.middle_pos_deg);
  const midA = Number.isFinite(Number(mids[base])) ? Number(mids[base]) : 0;
  const midB = Number.isFinite(Number(mids[base + 1])) ? Number(mids[base + 1]) : 0;
  const dirA = directionForSlot(cfg, base);
  const dirB = directionForSlot(cfg, base + 1);
  const safeCmdA = clampMotorDeg(cmdA);
  const safeCmdB = clampMotorDeg(cmdB);

  return {
    targetA: clampHardwareDeg(midA + dirA * safeCmdA),
    targetB: clampHardwareDeg(midB + dirB * safeCmdB),
    cmdA: safeCmdA,
    cmdB: safeCmdB,
  };
}

function resolveTrainingLateralPairTargets(
  handCfg: HandConfig | undefined,
  pairIndex: number,
  closeNorm: number,
  sideNorm: number,
  openCommandDeg: number
): { targetA: number; targetB: number; cmdA: number; cmdB: number } | null {
  if (Math.abs(sideNorm) < 1e-6 || closeNorm > 0.05) {
    return null;
  }

  const cfg = handCfg ?? buildDefaultHand('right');
  const presets = TRAINING_LATERAL_PRESETS[cfg.hand]?.[pairIndex];
  if (!presets) {
    return null;
  }

  const centerOpen = pairTargetsFromCloseSide(cfg, pairIndex, openCommandDeg, 0);
  const targetPreset = sideNorm < 0 ? presets.left : presets.right;
  const mix = Math.max(0, Math.min(1, Math.abs(sideNorm)));
  return pairTargetsFromCommands(
    cfg,
    pairIndex,
    lerp(centerOpen.cmdA, targetPreset[0], mix),
    lerp(centerOpen.cmdB, targetPreset[1], mix)
  );
}

function buildLiveMotorRows(
  handCfg: HandConfig | undefined,
  detectedIds: number[],
  handMotorDegrees: Record<number, number>
): Array<{
  slot: number;
  shortLabel: string;
  label: string;
  id: number;
  detected: boolean;
  deg: number | null;
  hwDeg: number | null;
}> {
  const cfg = handCfg ?? buildDefaultHand('right');
  const ids = cfg.ids ?? [];
  const detected = new Set(detectedIds);

  return Array.from({ length: 8 }, (_, slot) => {
    const motorId = Number(ids[slot]);
    const raw = Number(handMotorDegrees[motorId]);
    const hwDeg = Number.isFinite(raw) ? raw : null;
    const logicalDeg = hwDeg !== null ? motorLogicalFromHardware(cfg, slot, hwDeg) : null;
    return {
      slot,
      shortLabel: MOTOR_SLOT_SHORT_LABELS[slot] ?? `M${slot + 1}`,
      label: MOTOR_SLOT_LABELS[slot] ?? `Motor ${slot + 1}`,
      id: motorId,
      detected: detected.has(motorId),
      deg: logicalDeg,
      hwDeg,
    };
  });
}

export default function App(): JSX.Element {
  const [mode, setMode] = useState<Mode>('Setup');
  const [dashboardSimpleMode, setDashboardSimpleMode] = useState<boolean>(readDashboardSimpleModeDefault);
  const [ports, setPorts] = useState<PortInfo[]>([]);
  const [appState, setAppState] = useState<StateResponse | null>(null);
  const [arduinoDevices, setArduinoDevices] = useState<Esp32Device[]>([]);
  const [arduinoDevicesSummary, setArduinoDevicesSummary] = useState<ArduinoDevicesSummary>({
    esp32Count: 0,
    handCapabilities: 0,
    leftHands: 0,
    rightHands: 0,
    bothCapableEsp32: 0,
  });
  const [arduinoDevicesWarning, setArduinoDevicesWarning] = useState<string>('');
  const [arduinoDevicesError, setArduinoDevicesError] = useState<string>('');
  const [esp32DiscoveryLoading, setEsp32DiscoveryLoading] = useState<boolean>(false);
  const [esp32DiscoveryStatus, setEsp32DiscoveryStatus] = useState<string>('En attente de scan ESP32');
  const [esp32DiscoveryLastScanMs, setEsp32DiscoveryLastScanMs] = useState<number>(0);
  const [arduinoHandProfile, setArduinoHandProfile] = useState<ArduinoHandProfileResponse | null>(null);

  const [selectedPort, setSelectedPort] = useState<string>('AUTO');
  const [setupViewMode, setSetupViewMode] = useState<'simple' | 'advanced'>('simple');
  const [setupAutoStartupEnabled, setSetupAutoStartupEnabled] = useState<boolean>(true);
  const [setupAutoDetectedIdsText, setSetupAutoDetectedIdsText] = useState<string>('');
  const [multiHandPorts, setMultiHandPorts] = useState<Record<HandName, string>>({ right: '', left: '' });
  const [autoRouteByHand, setAutoRouteByHand] = useState<boolean>(true);
  const [controllerAssignmentsJson, setControllerAssignmentsJson] = useState<string>('');
  const [baudrate, setBaudrate] = useState<number>(1_000_000);
  const [timeoutSec, setTimeoutSec] = useState<number>(0.1);
  const [scanMin, setScanMin] = useState<number>(1);
  const [scanMax, setScanMax] = useState<number>(30);

  const [probeIds, setProbeIds] = useState<number[]>([]);
  const [probeMode, setProbeMode] = useState<string>('');
  const [autoConnectOnPlug, setAutoConnectOnPlug] = useState<boolean>(true);
  const [auditWaitSec, setAuditWaitSec] = useState<number>(8);
  const [connectionAuditJson, setConnectionAuditJson] = useState<string>('');
  const [diagBaudratesText, setDiagBaudratesText] = useState<string>('1000000,115200,500000');
  const [bridgeDiagnosis, setBridgeDiagnosis] = useState<BridgeDiagnosisReport | null>(null);
  const [flashCheck, setFlashCheck] = useState<Esp32FlashCheck | null>(null);
  const [flashFqbn, setFlashFqbn] = useState<string>('esp32:esp32:esp32s3');
  const [flashPortOverride, setFlashPortOverride] = useState<string>('');
  const [flashExtraFlags, setFlashExtraFlags] = useState<string>('');
  const [flashWifiSsid, setFlashWifiSsid] = useState<string>('AmazingHand-Setup');
  const [flashWifiPassword, setFlashWifiPassword] = useState<string>('change-me');
  const [flashWifiTcpPort, setFlashWifiTcpPort] = useState<number>(7777);
  const [flashWifiHost, setFlashWifiHost] = useState<string>('esp32.local');
  const [flashResult, setFlashResult] = useState<Esp32FlashResult | null>(null);
  const [flashStatus, setFlashStatus] = useState<string>('Idle');
  const [flashLiveLogs, setFlashLiveLogs] = useState<string[]>([]);
  const [flashElapsedSec, setFlashElapsedSec] = useState<number>(0);
  const [preflight, setPreflight] = useState<PreflightReport | null>(null);

  const [hands, setHands] = useState<Record<HandName, HandConfig>>({
    right: buildDefaultHand('right'),
    left: buildDefaultHand('left'),
  });
  const [handDraft, setHandDraft] = useState<Record<HandName, HandDraft>>({
    right: { idsText: '', middleText: '' },
    left: { idsText: '', middleText: '' },
  });
  const [activeHand, setActiveHand] = useState<HandName>('right');
  const setupHand: HandName = activeHand;
  const [calibrationViewMode, setCalibrationViewMode] = useState<'simple' | 'advanced'>('simple');
  const [calibFlowMode, setCalibFlowMode] = useState<'new' | 'recalibrate'>('new');
  const [calibSlot, setCalibSlot] = useState<number>(0);
  const [calibDetectedId, setCalibDetectedId] = useState<number | null>(null);
  const [calibMotorDeg, setCalibMotorDeg] = useState<number | null>(null);
  const [calibNudgeDeg, setCalibNudgeDeg] = useState<number>(10);
  const [simpleAutoChainEnabled, setSimpleAutoChainEnabled] = useState<boolean>(false);
  const [simpleAutoAwaitingUnplug, setSimpleAutoAwaitingUnplug] = useState<boolean>(false);
  const [simpleAutoLastSeenId, setSimpleAutoLastSeenId] = useState<number | null>(null);
  const [simpleAutoLastProbeIds, setSimpleAutoLastProbeIds] = useState<number[]>([]);
  const [simpleAutoRuntimeMessage, setSimpleAutoRuntimeMessage] = useState<string>('');
  const [calibProgressByHand, setCalibProgressByHand] = useState<Record<HandName, boolean[]>>({
    right: emptyCalibrationProgress(),
    left: emptyCalibrationProgress(),
  });
  const guidedIdHand: HandName = activeHand;
  const [guidedIdSlots, setGuidedIdSlots] = useState<Record<HandName, string[]>>({
    right: emptyIdSlots(),
    left: emptyIdSlots(),
  });

  const [safety, setSafety] = useState<SafetyConfig>({
    max_speed: 5,
    close_angle_deg: 90,
    open_angle_deg: 35,
  });
  const [safetyDraft, setSafetyDraft] = useState<SafetyDraft>({
    max_speed: '5',
    close_angle_deg: '90',
    open_angle_deg: '35',
  });
  const [safetyDraftDirty, setSafetyDraftDirty] = useState<boolean>(false);
  const openCommandDeg = useMemo(
    () => clampMotorDeg(-Math.abs(Number(safety.open_angle_deg) || 35)),
    [safety.open_angle_deg]
  );
  const closeCommandDeg = useMemo(
    () => clampMotorDeg(Math.abs(Number(safety.close_angle_deg) || 90)),
    [safety.close_angle_deg]
  );

  const runHand: HandName = activeHand;
  const [runCycles, setRunCycles] = useState<number>(1);
  const [runPause, setRunPause] = useState<number>(0.5);
  const threeHand: HandName = activeHand;
  const [threeFullscreen, setThreeFullscreen] = useState<boolean>(false);
  const [fingerStates, setFingerStates] = useState<Record<HandName, FingerState[]>>({
    right: defaultFingerStates(),
    left: defaultFingerStates(),
  });
  const [motorDegrees, setMotorDegrees] = useState<Record<HandName, Record<number, number>>>({
    right: {},
    left: {},
  });
  const [selectedMotorSlot, setSelectedMotorSlot] = useState<number | null>(null);
  const [threeMotorControlMode, setThreeMotorControlMode] = useState<ThreeMotorControlMode>('pair');
  const [pairCloseByHand, setPairCloseByHand] = useState<Record<HandName, number[]>>({
    right: [0, 0, 0, 0],
    left: [0, 0, 0, 0],
  });
  const [pairSideByHand, setPairSideByHand] = useState<Record<HandName, number[]>>({
    right: [0, 0, 0, 0],
    left: [0, 0, 0, 0],
  });
  const [motorTelemetryEnabled, setMotorTelemetryEnabled] = useState<boolean>(true);
  const [motorTelemetryIntervalMs, setMotorTelemetryIntervalMs] = useState<number>(350);

  const [oldId, setOldId] = useState<number>(1);
  const [newId, setNewId] = useState<number>(2);

  const [monitorEnabled, setMonitorEnabled] = useState<boolean>(true);
  const [monitorIntervalMs, setMonitorIntervalMs] = useState<number>(1200);

  const [auditHands, setAuditHands] = useState<Record<HandName, boolean>>({ right: true, left: true });
  const [auditScans, setAuditScans] = useState<number>(3);
  const [auditReportText, setAuditReportText] = useState<string>('');
  const [auditReportPath, setAuditReportPath] = useState<string>('');
  const [reports, setReports] = useState<ReportMeta[]>([]);

  const [busy, setBusy] = useState<BusyMap>({});
  const [info, setInfo] = useState<string>('Ready');
  const [error, setError] = useState<string>('');
  const [events, setEvents] = useState<string[]>([]);

  const initializedRef = useRef<boolean>(false);
  const connectedRef = useRef<boolean>(false);
  const activeControllerPortRef = useRef<string>('');
  const prevDevicesRef = useRef<string[]>([]);
  const lastAutoConnectMsRef = useRef<number>(0);
  const setupAutoLastAttemptMsRef = useRef<number>(0);
  const setupAutoConnectInFlightRef = useRef<boolean>(false);
  const threeStageRef = useRef<HTMLElement | null>(null);
  const motorSliderTimerRef = useRef<Record<string, number>>({});
  const simpleAutoTickBusyRef = useRef<boolean>(false);
  const arduinoDiscoveryInFlightRef = useRef<boolean>(false);
  const flashLivePollRef = useRef<number | null>(null);
  const flashElapsedTimerRef = useRef<number | null>(null);
  const flashStartedAtRef = useRef<number>(0);
  const activeHandAutoStateRef = useRef<{ candidate: HandName | null; streak: number; lastSwitchMs: number }>({
    candidate: null,
    streak: 0,
    lastSwitchMs: 0,
  });
  const activeHandManualLockUntilRef = useRef<number>(0);

  const connected = Boolean(appState?.connected);
  const autoHandPorts = useMemo<Record<HandName, string>>(
    () => inferAutoHandPortsFromDevices(arduinoDevices),
    [arduinoDevices]
  );
  const resolvedHandPorts = useMemo<Record<HandName, string>>(() => {
    return {
      right: String(multiHandPorts.right || '').trim() || autoHandPorts.right,
      left: String(multiHandPorts.left || '').trim() || autoHandPorts.left,
    };
  }, [autoHandPorts.left, autoHandPorts.right, multiHandPorts.left, multiHandPorts.right]);
  const connectedTargetSet = useMemo(() => {
    const targets = new Set<string>();
    for (const device of arduinoDevices) {
      if (device.connected) {
        const target = normalizeDeviceTarget(device);
        if (target) {
          targets.add(target);
        }
      }
    }
    const connectedPort = String(appState?.connected_port || '').trim();
    if (connectedPort) {
      targets.add(connectedPort);
    }
    return targets;
  }, [arduinoDevices, appState?.connected_port]);
  const routedHandsByTarget = useMemo(() => {
    const mapped = new Map<string, HandName[]>();
    const assign = (hand: HandName): void => {
      const target = String(resolvedHandPorts[hand] || '').trim();
      if (!target) {
        return;
      }
      const current = mapped.get(target) ?? [];
      if (!current.includes(hand)) {
        mapped.set(target, [...current, hand]);
      }
    };
    assign('right');
    assign('left');
    return mapped;
  }, [resolvedHandPorts.left, resolvedHandPorts.right]);
  const routedControllerTargets = useMemo(() => Array.from(routedHandsByTarget.keys()), [routedHandsByTarget]);
  const routedActiveControllerCount = useMemo(
    () => routedControllerTargets.filter((target) => connectedTargetSet.has(target)).length,
    [connectedTargetSet, routedControllerTargets]
  );
  const splitRoutingActive =
    autoRouteByHand
    && Boolean(resolvedHandPorts.left)
    && Boolean(resolvedHandPorts.right)
    && resolvedHandPorts.left !== resolvedHandPorts.right;
  const canUseDualControllerBatch =
    connected
    && !splitRoutingActive;

  useEffect(() => {
    connectedRef.current = connected;
  }, [connected]);

  useEffect(() => {
    activeControllerPortRef.current = String(appState?.connected_port || '');
  }, [appState?.connected_port]);

  useEffect(() => {
    if (typeof window === 'undefined') {
      return;
    }
    window.localStorage.setItem(DASHBOARD_SIMPLE_MODE_KEY, dashboardSimpleMode ? 'true' : 'false');
  }, [dashboardSimpleMode]);

  useEffect(() => {
    if (dashboardSimpleMode) {
      setSetupViewMode('simple');
      setCalibrationViewMode('simple');
    }
  }, [dashboardSimpleMode]);

  useEffect(() => {
    setCalibSlot(0);
    setCalibDetectedId(null);
    setCalibMotorDeg(null);
    setSimpleAutoAwaitingUnplug(false);
    setSimpleAutoLastSeenId(null);
    setSimpleAutoLastProbeIds([]);
    setSimpleAutoRuntimeMessage('');
  }, [setupHand]);

  useEffect(() => {
    return () => {
      const timers = Object.values(motorSliderTimerRef.current);
      for (const timer of timers) {
        window.clearTimeout(timer);
      }
    };
  }, []);

  const pushEvent = useCallback((text: string) => {
    const line = `[${nowTag()}] ${text}`;
    setEvents((prev) => [line, ...prev].slice(0, 20));
  }, []);

  const logFrontendDebug = useCallback((event: string, payload?: Record<string, unknown>, level = 'INFO') => {
    const safeEvent = String(event || '').trim() || 'frontend_event';
    const safeLevel = String(level || 'INFO').trim().toUpperCase();
    const body = {
      level: safeLevel,
      event: safeEvent,
      payload: {
        ...(payload ?? {}),
        ts: Date.now(),
      },
    };
    void apiPost('/api/debug/frontend-log', body).catch(() => {
      // Never block UI actions on debug log transport errors.
    });
  }, []);

  const setActiveHandManual = useCallback((nextHand: HandName) => {
    activeHandManualLockUntilRef.current = Date.now() + AUTO_HAND_MANUAL_LOCK_MS;
    activeHandAutoStateRef.current = {
      candidate: null,
      streak: 0,
      lastSwitchMs: Date.now(),
    };
    setActiveHand(nextHand);
  }, []);

  const tryAutoSwitchActiveHand = useCallback(
    (
      candidate: HandName,
      options: {
        source: string;
        scoreRight?: number;
        scoreLeft?: number;
        strong?: boolean;
        silent?: boolean;
      }
    ): boolean => {
      const now = Date.now();
      if (now < activeHandManualLockUntilRef.current) {
        return false;
      }
      if (candidate === activeHand) {
        activeHandAutoStateRef.current.candidate = null;
        activeHandAutoStateRef.current.streak = 0;
        return false;
      }

      const scoreRight = Number(options.scoreRight ?? 0);
      const scoreLeft = Number(options.scoreLeft ?? 0);
      const scoreGap = Math.abs(scoreRight - scoreLeft);
      const strong = Boolean(options.strong) || scoreGap >= AUTO_HAND_CONFIDENT_GAP;
      const minIntervalMs = strong ? 500 : AUTO_HAND_MIN_SWITCH_INTERVAL_MS;
      if (now - activeHandAutoStateRef.current.lastSwitchMs < minIntervalMs) {
        return false;
      }

      if (activeHandAutoStateRef.current.candidate !== candidate) {
        activeHandAutoStateRef.current.candidate = candidate;
        activeHandAutoStateRef.current.streak = 1;
        return false;
      }

      activeHandAutoStateRef.current.streak += 1;
      const requiredStreak = strong ? 1 : AUTO_HAND_SWITCH_STREAK;
      if (activeHandAutoStateRef.current.streak < requiredStreak) {
        return false;
      }

      activeHandAutoStateRef.current = {
        candidate: null,
        streak: 0,
        lastSwitchMs: now,
      };
      setActiveHand(candidate);
      const message = `Auto hand stable (${options.source}): ${candidate} (right=${scoreRight}, left=${scoreLeft})`;
      if (!options.silent) {
        setInfo(message);
      }
      pushEvent(message);
      return true;
    },
    [activeHand, pushEvent]
  );

  useEffect(() => {
    const inferred = inferHandFromDetectedIds(probeIds, hands.right?.ids ?? [], hands.left?.ids ?? []);
    if (!inferred.hand) {
      return;
    }
    tryAutoSwitchActiveHand(inferred.hand, {
      source: 'state-probe',
      scoreRight: inferred.scoreRight,
      scoreLeft: inferred.scoreLeft,
      silent: true,
    });
  }, [probeIds, hands, tryAutoSwitchActiveHand]);

  useEffect(() => {
    const profile = arduinoHandProfile?.handProfile;
    if (profile !== 'left' && profile !== 'right') {
      return;
    }
    tryAutoSwitchActiveHand(profile, {
      source: 'arduino-profile',
      scoreRight: profile === 'right' ? 10 : 0,
      scoreLeft: profile === 'left' ? 10 : 0,
      strong: true,
      silent: true,
    });
  }, [arduinoHandProfile?.handProfile, tryAutoSwitchActiveHand]);

  const setBusyFlag = useCallback((key: string, value: boolean) => {
    setBusy((prev) => ({ ...prev, [key]: value }));
  }, []);

  const runTask = useCallback(
    async <T,>(key: string, task: () => Promise<T>): Promise<T | null> => {
      setBusyFlag(key, true);
      setError('');
      try {
        return await task();
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setError(message);
        pushEvent(`Error: ${message}`);
        return null;
      } finally {
        setBusyFlag(key, false);
      }
    },
    [pushEvent, setBusyFlag]
  );

  const syncHandState = useCallback((hand: HandName, cfg: HandConfig) => {
    const nextCfg: HandConfig = {
      hand,
      ids: toNumberArray(cfg.ids),
      middle_pos_deg: toNumberArray(cfg.middle_pos_deg),
      motor_direction: normalizeMotorDirections(cfg.motor_direction),
    };
    setHands((prev) => ({ ...prev, [hand]: nextCfg }));
    setHandDraft((prev) => ({
      ...prev,
      [hand]: {
        idsText: numbersToText(nextCfg.ids),
        middleText: numbersToText(nextCfg.middle_pos_deg),
      },
    }));
  }, []);

  const setHandPoseState = useCallback((hand: HandName, state: FingerState) => {
    setFingerStates((prev) => ({
      ...prev,
      [hand]: [state, state, state, state],
    }));
  }, []);

  const loadHand = useCallback(
    async (hand: HandName) => {
      const data = await apiGet<HandConfig>(`/api/hands/${hand}`);
      syncHandState(hand, data);
    },
    [syncHandState]
  );

  const refreshState = useCallback(async () => {
    const data = await apiGet<StateResponse>('/api/state');
    setAppState(data);

    const config = asRecord(data.config);
    const serialCfg = asRecord(config.serial);
    const safetyCfg = asRecord(config.safety);
    const scanCfg = asRecord(config.scan);
    const handsCfg = asRecord(config.hands);

    const rightCfg = handFromUnknown('right', handsCfg.right);
    const leftCfg = handFromUnknown('left', handsCfg.left);

    syncHandState('right', rightCfg);
    syncHandState('left', leftCfg);

    const stateProbeIds = Array.isArray(data.last_probe_ids)
      ? data.last_probe_ids.map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0)
      : [];
    setProbeIds(stateProbeIds);

    const maxSpeed = Number(safetyCfg.max_speed);
    const closeAngle = Number(safetyCfg.close_angle_deg);
    const openAngle = Number(safetyCfg.open_angle_deg);
    const normalizedSafety = {
      max_speed: Number.isFinite(maxSpeed) ? maxSpeed : 5,
      close_angle_deg: Number.isFinite(closeAngle) ? closeAngle : 90,
      open_angle_deg: Number.isFinite(openAngle) ? openAngle : 35,
    };
    setSafety(normalizedSafety);
    if (!safetyDraftDirty) {
      setSafetyDraft({
        max_speed: String(normalizedSafety.max_speed),
        close_angle_deg: String(normalizedSafety.close_angle_deg),
        open_angle_deg: String(normalizedSafety.open_angle_deg),
      });
    }

    const minId = Number(scanCfg.min_id);
    const maxId = Number(scanCfg.max_id);
    setScanMin(Number.isFinite(minId) ? minId : 1);
    setScanMax(Number.isFinite(maxId) ? maxId : 30);

    if (!initializedRef.current) {
      const defaultPort = String(serialCfg.port ?? '').trim();
      const defaultBaudrate = Number(serialCfg.baudrate);
      const defaultTimeout = Number(serialCfg.timeout);

      setSelectedPort(defaultPort ? defaultPort : 'AUTO');
      setBaudrate(Number.isFinite(defaultBaudrate) ? defaultBaudrate : 1_000_000);
      setTimeoutSec(Number.isFinite(defaultTimeout) ? defaultTimeout : 0.1);
      initializedRef.current = true;
    }
  }, [safetyDraftDirty, syncHandState]);

  const refreshArduinoDiscovery = useCallback(
    async (silent = false, trigger: 'auto' | 'manual' | 'bootstrap' = 'auto'): Promise<boolean> => {
      if (busy.flash_esp32) {
        setEsp32DiscoveryStatus('Flash en cours: scan ESP32 temporairement suspendu.');
        return true;
      }
      if (arduinoDiscoveryInFlightRef.current) {
        return true;
      }
      arduinoDiscoveryInFlightRef.current = true;
      setEsp32DiscoveryLoading(true);
      setEsp32DiscoveryStatus(
        trigger === 'manual'
          ? 'Scan ESP32 manuel en cours...'
          : trigger === 'bootstrap'
            ? 'Initialisation: scan ESP32...'
            : 'Scan ESP32 en cours...'
      );
      let ok = true;
      const startedAt = performance.now();
      logFrontendDebug('esp32_discovery_start', { trigger, silent });
      try {
        try {
          const payload = await apiGet<ArduinoDevicesResponse>('/arduino/devices');
          const list = Array.isArray(payload.data) ? payload.data : [];
          setArduinoDevices(list);
          const summary = payload.summary ?? {
            esp32Count: list.length,
            handCapabilities: list.reduce((sum, d) => sum + (Number(d.handCount) || 0), 0),
            leftHands: list.filter((d) => (d.hands ?? []).includes('left')).length,
            rightHands: list.filter((d) => (d.hands ?? []).includes('right')).length,
            bothCapableEsp32: list.filter((d) => {
              const hs = d.hands ?? [];
              return hs.includes('left') && hs.includes('right');
            }).length,
          };
          setArduinoDevicesSummary(summary);
          setArduinoDevicesWarning(payload.warning || '');
          setArduinoDevicesError('');
          setEsp32DiscoveryLastScanMs(Date.now());
          const elapsed = Math.round(performance.now() - startedAt);
          setEsp32DiscoveryStatus(`Scan termine en ${elapsed} ms: ${list.length} ESP32 detecte(s)`);
          logFrontendDebug('esp32_discovery_done', {
            trigger,
            elapsedMs: elapsed,
            count: list.length,
            summary,
            warning: payload.warning || null,
          });
          if (!silent || trigger === 'manual') {
            pushEvent(
              `ESP32 scan ${elapsed}ms -> ${summary.esp32Count} devices, ${summary.handCapabilities} hand(s), warning=${payload.warning ? 'yes' : 'no'}`
            );
          }
          const active = list.find((d) => d.role === 'active_bridge');
          if (active) {
            const activeHands = active.hands ?? [];
            const inferredProfile: HandProfile =
              activeHands.length >= 2 ? 'both' : activeHands[0] === 'left' ? 'left' : activeHands[0] === 'right' ? 'right' : active.handProfile;
            setArduinoHandProfile({
              connected: Boolean(active.connected),
              simulation: Boolean(active.simulation),
              transport: active.transport === 'tcp' ? 'tcp' : 'serial',
              target: String(active.target || active.portPath || ''),
              handProfile: inferredProfile,
              handProfileSource: active.handProfileSource,
              motorCount: active.motorCount ?? (activeHands.length >= 2 ? 2 : activeHands.length === 1 ? 1 : null),
              warning: payload.warning || null,
            });
          }
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          setArduinoDevices([]);
          setArduinoDevicesSummary({
            esp32Count: 0,
            handCapabilities: 0,
            leftHands: 0,
            rightHands: 0,
            bothCapableEsp32: 0,
          });
          setArduinoDevicesError(message);
          setArduinoDevicesWarning('');
          setEsp32DiscoveryStatus(`Scan ESP32 en erreur: ${message}`);
          logFrontendDebug('esp32_discovery_error', { trigger, message }, 'ERROR');
          if (!silent) {
            pushEvent(`ESP32 discovery failed: ${message}`);
          }
          ok = false;
        }
      } finally {
        setEsp32DiscoveryLoading(false);
        arduinoDiscoveryInFlightRef.current = false;
      }

      return ok;
    },
    [busy.flash_esp32, logFrontendDebug, pushEvent]
  );

  useEffect(() => {
    if (!autoRouteByHand) {
      return;
    }
    const nextRight = autoHandPorts.right;
    const nextLeft = autoHandPorts.left;
    if (!nextRight && !nextLeft) {
      return;
    }

    setMultiHandPorts((prev) => {
      const merged = {
        right: nextRight || prev.right || '',
        left: nextLeft || prev.left || '',
      };
      if (merged.right === prev.right && merged.left === prev.left) {
        return prev;
      }
      return merged;
    });
  }, [autoHandPorts.left, autoHandPorts.right, autoRouteByHand]);

  const autoSelectActiveHandFromDetected = useCallback(
    (ids: number[], source: string, silent = false): HandName | null => {
      const inferred = inferHandFromDetectedIds(ids, hands.right?.ids ?? [], hands.left?.ids ?? []);
      if (!inferred.hand) {
        return null;
      }
      tryAutoSwitchActiveHand(inferred.hand, {
        source,
        scoreRight: inferred.scoreRight,
        scoreLeft: inferred.scoreLeft,
        silent,
      });
      return inferred.hand;
    },
    [hands, tryAutoSwitchActiveHand]
  );

  const connectController = useCallback(
    async (forceAuto: boolean) => {
      const useAuto = forceAuto || selectedPort === 'AUTO';
      const body: Record<string, unknown> = {
        baudrate,
        timeout: timeoutSec,
        auto_detect: useAuto,
      };
      if (!useAuto) {
        const port = selectedPort.trim();
        if (!port) {
          throw new Error('Select a port or use AUTO');
        }
        body.port = port;
      }

      const result = await apiPost<{ port: string; board_type: string }>('/api/connect', body);
      setInfo(`Connected on ${result.port} (${result.board_type})`);
      pushEvent(`Connected on ${result.port} (${result.board_type})`);
      activeControllerPortRef.current = result.port;
      await refreshState();
    },
    [baudrate, timeoutSec, selectedPort, pushEvent, refreshState]
  );

  const refreshPorts = useCallback(async () => {
    const data = await apiGet<PortsResponse>('/api/ports');
    setPorts(data.ports);

    const current = data.ports.map((p) => p.device).sort();
    const previous = prevDevicesRef.current;
    const added = current.filter((p) => !previous.includes(p));
    const removed = previous.filter((p) => !current.includes(p));

    if (added.length > 0) {
      pushEvent(`Ports added: ${added.join(', ')}`);
    }
    if (removed.length > 0) {
      pushEvent(`Ports removed: ${removed.join(', ')}`);
    }

    if (
      previous.length > 0 &&
      autoConnectOnPlug &&
      added.length > 0 &&
      !connectedRef.current &&
      Date.now() - lastAutoConnectMsRef.current > 8000
    ) {
      lastAutoConnectMsRef.current = Date.now();
      pushEvent('Auto-connect triggered after hot-plug');
      void runTask('connect', async () => {
        await connectController(true);
        return true;
      });
    }

    prevDevicesRef.current = current;
  }, [autoConnectOnPlug, connectController, pushEvent, runTask]);

  const probeBus = useCallback(
    async (silent = false) => {
      const payload = {
        min_id: Math.max(1, Math.floor(scanMin)),
        max_id: Math.max(Math.floor(scanMin), Math.floor(scanMax)),
      };
      const result = await apiPost<{ ids: number[]; mode: string }>('/api/probe', payload);
      const ids = (result.ids ?? []).map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0);
      setProbeIds(ids);
      autoSelectActiveHandFromDetected(ids, 'probe', silent);
      setProbeMode(result.mode ?? '');
      if (!silent) {
        setInfo(`Probe OK: ${ids.length} motors`);
        pushEvent(`Probe found IDs: ${ids.join(', ') || 'none'}`);
      }
      return {
        ids,
        mode: result.mode ?? '',
      };
    },
    [scanMin, scanMax, pushEvent, autoSelectActiveHandFromDetected]
  );

  const disconnectController = useCallback(async () => {
    await apiPost('/api/disconnect', {});
    setInfo('Disconnected');
    pushEvent('Disconnected');
    setProbeIds([]);
    setProbeMode('');
    activeControllerPortRef.current = '';
    await refreshState();
  }, [pushEvent, refreshState]);

  const ensureControllerForHand = useCallback(
    async (hand: HandName, silent = true): Promise<string> => {
      const current = activeControllerPortRef.current || String(appState?.connected_port || '');
      if (!autoRouteByHand) {
        return current;
      }

      const targetPort = String(resolvedHandPorts[hand] || '').trim();
      if (!targetPort) {
        return current;
      }
      if (connectedRef.current && current === targetPort) {
        return targetPort;
      }

      const result = await apiPost<{ port: string; board_type: string }>('/api/connect', {
        port: targetPort,
        baudrate,
        timeout: timeoutSec,
        auto_detect: false,
      });
      activeControllerPortRef.current = result.port;
      if (!silent) {
        setInfo(`${hand}: routed to ${result.port}`);
      }
      pushEvent(`${hand}: routed controller ${result.port}`);
      await refreshState();
      return result.port;
    },
    [appState?.connected_port, autoRouteByHand, resolvedHandPorts, baudrate, timeoutSec, pushEvent, refreshState]
  );

  const runAutoAssignHandControllers = useCallback(async () => {
    const candidates = ports.filter((p) => isSetupControllerCandidate(p.board_type));
    if (candidates.length === 0) {
      throw new Error('No controller candidate found (ESP32 / USB-UART / Arduino)');
    }

    const previousPort = activeControllerPortRef.current || String(appState?.connected_port || '');
    const expectedRight = (hands.right?.ids ?? []).map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0);
    const expectedLeft = (hands.left?.ids ?? []).map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0);
    const scanPayload = {
      min_id: Math.max(1, Math.floor(scanMin)),
      max_id: Math.max(Math.floor(scanMin), Math.floor(scanMax)),
    };

    const reports: Array<{
      port: string;
      board_type: string;
      ids: number[];
      score_right: number;
      score_left: number;
      error?: string;
    }> = [];

    for (const candidate of candidates) {
      try {
        const connectedNow = await apiPost<{ port: string; board_type: string }>('/api/connect', {
          port: candidate.device,
          baudrate,
          timeout: timeoutSec,
          auto_detect: false,
        });
        activeControllerPortRef.current = connectedNow.port;
        const probe = await apiPost<{ ids: number[] }>('/api/probe', scanPayload);
        const ids = (probe.ids ?? []).map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0);
        reports.push({
          port: candidate.device,
          board_type: candidate.board_type,
          ids,
          score_right: intersectionCount(ids, expectedRight),
          score_left: intersectionCount(ids, expectedLeft),
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        reports.push({
          port: candidate.device,
          board_type: candidate.board_type,
          ids: [],
          score_right: 0,
          score_left: 0,
          error: message,
        });
      }
    }

    const rankedRight = [...reports].sort((a, b) => b.score_right - a.score_right);
    const rankedLeft = [...reports].sort((a, b) => b.score_left - a.score_left);

    let rightPort = rankedRight[0]?.score_right > 0 ? rankedRight[0].port : '';
    let leftPort = rankedLeft[0]?.score_left > 0 ? rankedLeft[0].port : '';

    if (rightPort && leftPort && rightPort === leftPort && reports.length > 1) {
      const altLeft = rankedLeft.find((x) => x.port !== rightPort && x.score_left > 0);
      if (altLeft) {
        leftPort = altLeft.port;
      }
    }
    if (!rightPort && reports.length === 1) {
      rightPort = reports[0].port;
    }
    if (!leftPort && reports.length === 1) {
      leftPort = reports[0].port;
    }
    if (!leftPort && rightPort) {
      const same = reports.find((x) => x.port === rightPort && x.score_left > 0);
      if (same) {
        leftPort = rightPort;
      }
    }
    if (!rightPort && leftPort) {
      const same = reports.find((x) => x.port === leftPort && x.score_right > 0);
      if (same) {
        rightPort = leftPort;
      }
    }

    setMultiHandPorts({ right: rightPort, left: leftPort });
    setControllerAssignmentsJson(
      JSON.stringify(
        {
          expected: { right: expectedRight, left: expectedLeft },
          reports,
          assigned: { right: rightPort || null, left: leftPort || null },
        },
        null,
        2
      )
    );

    const restorePort = previousPort || rightPort || leftPort;
    if (restorePort) {
      try {
        const restored = await apiPost<{ port: string; board_type: string }>('/api/connect', {
          port: restorePort,
          baudrate,
          timeout: timeoutSec,
          auto_detect: false,
        });
        activeControllerPortRef.current = restored.port;
      } catch {
        // Keep discovered mapping even if restore fails.
      }
    }

    await refreshState();
    setInfo(`Auto controller assign: right=${rightPort || 'n/a'} | left=${leftPort || 'n/a'}`);
    pushEvent(`Controller mapping updated: right=${rightPort || 'n/a'}, left=${leftPort || 'n/a'}`);
  }, [ports, appState?.connected_port, hands, scanMin, scanMax, baudrate, timeoutSec, refreshState, pushEvent]);

  const runSetupAutoConnectAndProbe = useCallback(
    async (silent: boolean) => {
      if (busy.flash_esp32) {
        return false;
      }
      if (setupAutoConnectInFlightRef.current) {
        return false;
      }
      setupAutoConnectInFlightRef.current = true;
      try {
        const controllerCandidates = ports.filter((p) => isSetupControllerCandidate(p.board_type));
        if (controllerCandidates.length === 0) {
          if (silent) {
            return false;
          }
          throw new Error('No controller serial device detected (ESP32 / USB-UART / Arduino)');
        }

        const preferred = controllerCandidates.find((p) => p.device === selectedPort) ?? controllerCandidates[0];
        if (!connectedRef.current) {
          const result = await apiPost<{ port: string; board_type: string }>('/api/connect', {
            port: preferred.device,
            baudrate,
            timeout: timeoutSec,
            auto_detect: false,
          });
          setSelectedPort(preferred.device);
          setInfo(`Auto setup connected on ${result.port} (${result.board_type})`);
          pushEvent(`Setup auto-connect: ${result.port} (${result.board_type})`);
          await refreshState();
        }

        const probed = await probeBus(true);
        const ids = Array.isArray(probed.ids)
          ? probed.ids.map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0)
          : [];
        const targetHand =
          inferHandFromDetectedIds(ids, hands.right?.ids ?? [], hands.left?.ids ?? []).hand ?? setupHand;
        setSetupAutoDetectedIdsText(ids.join(', '));

        if (!silent) {
          if (ids.length > 0) {
            setGuidedIdSlots((prev) => {
              const next = [...(prev[targetHand] ?? emptyIdSlots())];
              for (let idx = 0; idx < 8; idx += 1) {
                next[idx] = ids[idx] !== undefined ? String(ids[idx]) : '';
              }
              return { ...prev, [targetHand]: next };
            });

            if (ids.length === 8) {
              setHandDraft((prev) => ({
                ...prev,
                [targetHand]: {
                  ...prev[targetHand],
                  idsText: numbersToText(ids.slice(0, 8)),
                },
              }));
            }
          }

          setInfo(`Auto setup complete: connected + probe done. IDs: ${ids.join(', ') || 'none'}`);
          pushEvent(`Setup auto: IDs detected ${ids.join(', ') || 'none'} (written to guided mapping for ${targetHand})`);
        } else {
          pushEvent(`Setup auto (silent): IDs ${ids.join(', ') || 'none'}`);
        }
        return true;
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (silent) {
          pushEvent(`Setup auto skipped: ${message}`);
          return false;
        }
        throw err;
      } finally {
        setupAutoConnectInFlightRef.current = false;
      }
    },
    [busy.flash_esp32, ports, selectedPort, baudrate, timeoutSec, pushEvent, refreshState, probeBus, setupHand, hands]
  );

  const runConnectionAudit = useCallback(async () => {
    setInfo('Step 1/2: snapshot captured. Unplug/replug now...');
    const result = await apiPost<Record<string, unknown>>('/api/connection-audit', {
      wait_seconds: Math.max(1, Math.min(30, auditWaitSec)),
      auto_connect_if_found: true,
    });
    setConnectionAuditJson(JSON.stringify(result, null, 2));
    setInfo('Connection audit completed');
    pushEvent('Connection audit completed');
    await refreshPorts();
    await refreshState();
  }, [auditWaitSec, pushEvent, refreshPorts, refreshState]);

  const runBridgeDiagnosis = useCallback(async () => {
    const baudrates = parseBaudrateList(diagBaudratesText);
    const selected = selectedPort.trim();
    const payload = {
      port: selected && selected !== 'AUTO' ? selected : undefined,
      baudrates,
      min_id: Math.max(1, Math.floor(scanMin)),
      max_id: Math.max(Math.floor(scanMin), Math.floor(scanMax)),
      timeout: Math.max(0.02, Math.min(0.5, Number(timeoutSec) || 0.08)),
      auto_connect_on_success: true,
    };

    const result = await apiPost<BridgeDiagnosisReport>('/api/diagnose/bridge', payload);
    setBridgeDiagnosis(result);
    if (Array.isArray(result.detected_ids)) {
      const ids = result.detected_ids.map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0);
      setProbeIds(ids);
      autoSelectActiveHandFromDetected(ids, 'assistant', false);
    }
    if (typeof result.working_baudrate === 'number' && Number.isFinite(result.working_baudrate)) {
      setBaudrate(result.working_baudrate);
    }
    setInfo(result.summary);
    pushEvent(`Assistant: ${result.summary}`);
    await refreshPorts();
    await refreshState();
  }, [diagBaudratesText, selectedPort, scanMin, scanMax, timeoutSec, pushEvent, refreshPorts, refreshState, autoSelectActiveHandFromDetected]);

  const refreshFlashCheck = useCallback(async () => {
    const result = await apiGet<Esp32FlashCheck>('/api/esp32/flash/check');
    setFlashCheck(result);
  }, []);

  const refreshEsp32FirmwareWifi = useCallback(async () => {
    const result = await apiGet<Esp32FirmwareWifiConfig>('/api/esp32/firmware/wifi');
    setFlashWifiSsid(String(result.ssid ?? ''));
    setFlashWifiPassword(String(result.password ?? ''));
    const parsedPort = Number(result.tcp_port);
    const safePort = Number.isFinite(parsedPort) ? Math.max(1, Math.min(65535, Math.floor(parsedPort))) : 7777;
    setFlashWifiTcpPort(safePort);
    setFlashWifiHost(String(result.device_host ?? ''));
  }, []);

  const saveEsp32FirmwareWifi = useCallback(async () => {
    const safePort = Math.max(1, Math.min(65535, Math.floor(Number(flashWifiTcpPort) || 7777)));
    const payload = {
      ssid: flashWifiSsid.trim(),
      password: flashWifiPassword,
      tcp_port: safePort,
      device_host: flashWifiHost.trim(),
    };
    const result = await apiPost<Esp32FirmwareWifiConfig>('/api/esp32/firmware/wifi', payload);
    setFlashWifiSsid(String(result.ssid ?? ''));
    setFlashWifiPassword(String(result.password ?? ''));
    setFlashWifiTcpPort(Number(result.tcp_port) || safePort);
    setFlashWifiHost(String(result.device_host ?? ''));
    setInfo(`ESP32 Wi-Fi config saved (${result.ssid || 'SSID vide'} @ ${result.device_host || 'host n/a'}:${result.tcp_port})`);
    pushEvent(`ESP32 Wi-Fi config saved (${result.ssid || 'SSID vide'} @ ${result.device_host || 'host n/a'}:${result.tcp_port})`);
  }, [flashWifiSsid, flashWifiPassword, flashWifiTcpPort, flashWifiHost, pushEvent]);

  const stopFlashLiveFeedback = useCallback(() => {
    if (flashLivePollRef.current !== null) {
      window.clearInterval(flashLivePollRef.current);
      flashLivePollRef.current = null;
    }
    if (flashElapsedTimerRef.current !== null) {
      window.clearInterval(flashElapsedTimerRef.current);
      flashElapsedTimerRef.current = null;
    }
    flashStartedAtRef.current = 0;
  }, []);

  const refreshFlashLiveLogs = useCallback(async () => {
    const payload = await apiGet<DebugBackendLogTailResponse>(
      `/api/debug/backend-log-tail?lines=180&contains=${encodeURIComponent('[ESP32_FLASH]')}`
    );
    setFlashLiveLogs(Array.isArray(payload.lines) ? payload.lines : []);
  }, []);

  const startFlashLiveFeedback = useCallback(() => {
    stopFlashLiveFeedback();
    flashStartedAtRef.current = Date.now();
    setFlashElapsedSec(0);
    void refreshFlashLiveLogs().catch(() => undefined);
    flashLivePollRef.current = window.setInterval(() => {
      void refreshFlashLiveLogs().catch(() => undefined);
    }, 900);
    flashElapsedTimerRef.current = window.setInterval(() => {
      if (!flashStartedAtRef.current) {
        return;
      }
      const elapsed = Math.max(0, Math.floor((Date.now() - flashStartedAtRef.current) / 1000));
      setFlashElapsedSec(elapsed);
    }, 250);
  }, [refreshFlashLiveLogs, stopFlashLiveFeedback]);

  useEffect(() => {
    return () => {
      stopFlashLiveFeedback();
    };
  }, [stopFlashLiveFeedback]);

  const runPreflightCheck = useCallback(async () => {
    const report = await apiGet<PreflightReport>('/api/preflight');
    setPreflight(report);

    if (!report.required_ok) {
      const msg = report.messages.join(' | ') || 'Required dependencies missing';
      setError(`Preflight: ${msg}`);
      pushEvent(`Preflight failed: ${msg}`);
    } else if (report.messages.length > 0) {
      const msg = report.messages.join(' | ');
      setInfo(`Preflight warning: ${msg}`);
      pushEvent(`Preflight warning: ${msg}`);
    } else {
      pushEvent('Preflight checks: all good');
    }
  }, [pushEvent]);

  const runEsp32Flash = useCallback(async () => {
    if (!flashCheck?.installed) {
      throw new Error('arduino-cli not found. Install it before flashing from GUI.');
    }
    if (!flashCheck.esp32_core_installed) {
      throw new Error('ESP32 core missing in arduino-cli. Install it before flashing.');
    }

    const portCandidate =
      flashPortOverride.trim() ||
      (selectedPort !== 'AUTO' ? selectedPort : '') ||
      appState?.connected_port ||
      '';
    const fqbn = flashFqbn.trim() || 'esp32:esp32:esp32s3';
    const wifiTcpPort = Math.max(1, Math.min(65535, Math.floor(Number(flashWifiTcpPort) || 7777)));
    const startedAt = new Date().toLocaleTimeString();
    setFlashResult(null);
    setFlashLiveLogs([]);
    startFlashLiveFeedback();
    setFlashStatus(`Started at ${startedAt}: compiling + uploading... this can take up to 90s.`);
    setInfo('ESP32 flash started. Wait for final result below.');
    pushEvent(`ESP32 flash started on ${portCandidate || 'auto-port'} (${fqbn})`);

    try {
      const result = await apiPost<Esp32FlashResult>('/api/esp32/flash', {
        port: portCandidate || undefined,
        fqbn,
        upload: true,
        extra_flags: flashExtraFlags.trim(),
        wifi_ssid: flashWifiSsid.trim(),
        wifi_password: flashWifiPassword,
        wifi_tcp_port: wifiTcpPort,
      });

      setFlashResult(result);
      setFlashStatus(result.message);
      setInfo(result.message);
      pushEvent(`ESP32 flash: ${result.message}`);
      if (result.auto_bus_flags && result.auto_bus_flags.trim()) {
        pushEvent(`ESP32 flash auto bus flags: ${result.auto_bus_flags}`);
      }
      if (!result.ok) {
        setError(`ESP32 flash failed: ${result.message}`);
      } else {
        setError('');
        if (result.port) {
          setSelectedPort(result.port);
        } else if (portCandidate) {
          setSelectedPort(portCandidate);
        }
        await refreshPorts();
        await refreshState();
      }
      await refreshFlashCheck();
      await refreshEsp32FirmwareWifi();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setFlashStatus(`Failed: ${message}`);
      throw err;
    } finally {
      await refreshFlashLiveLogs().catch(() => undefined);
      stopFlashLiveFeedback();
    }
  }, [
    flashCheck,
    flashPortOverride,
    selectedPort,
    appState?.connected_port,
    flashFqbn,
    flashExtraFlags,
    flashWifiSsid,
    flashWifiPassword,
    flashWifiTcpPort,
    pushEvent,
    refreshPorts,
    refreshState,
    refreshFlashCheck,
    refreshEsp32FirmwareWifi,
    refreshFlashLiveLogs,
    setFlashStatus,
    startFlashLiveFeedback,
    stopFlashLiveFeedback,
  ]);

  const saveHand = useCallback(
    async (hand: HandName) => {
      const ids = parseList(handDraft[hand].idsText, 8, 'int');
      const middle = parseList(handDraft[hand].middleText, 8, 'float');
      const motor_direction = normalizeMotorDirections(hands[hand]?.motor_direction);

      const result = await apiPut<HandConfig>(`/api/hands/${hand}`, {
        ids,
        middle_pos_deg: middle,
        motor_direction,
      });
      syncHandState(hand, result);
      setInfo(`Saved ${hand} configuration`);
      pushEvent(`${hand}: config saved`);
    },
    [handDraft, hands, pushEvent, syncHandState]
  );

  const captureMiddle = useCallback(
    async (hand: HandName) => {
      await ensureControllerForHand(hand, true);
      const result = await apiPost<{
        middle_pos_deg: number[];
        failed_ids?: number[];
        warning?: string;
        partial?: boolean;
      }>(`/api/hands/${hand}/capture-middle`, {});
      const next = {
        ...hands[hand],
        middle_pos_deg: result.middle_pos_deg ?? [],
      };
      syncHandState(hand, next);
      const failed = Array.isArray(result.failed_ids) ? result.failed_ids : [];
      if (result.partial && failed.length > 0) {
        const message = result.warning || `${hand}: middle captured with partial read errors on IDs ${failed.join(', ')}`;
        setInfo(message);
        pushEvent(message);
      } else {
        setInfo(`${hand}: middle captured`);
        pushEvent(`${hand}: middle calibration captured`);
      }
    },
    [ensureControllerForHand, hands, pushEvent, syncHandState]
  );

  const setTorque = useCallback(
    async (hand: HandName, modeValue: number) => {
      await ensureControllerForHand(hand, true);
      await apiPost(`/api/hands/${hand}/torque`, { mode: modeValue });
      setInfo(`${hand}: torque mode ${modeValue}`);
      pushEvent(`${hand}: torque mode ${modeValue}`);
    },
    [ensureControllerForHand, pushEvent]
  );

  const saveSafety = useCallback(async () => {
    const parseDraftNumber = (label: string, raw: string): number => {
      const value = Number(raw.trim().replace(',', '.'));
      if (!Number.isFinite(value)) {
        throw new Error(`${label}: invalid number`);
      }
      return value;
    };

    const maxSpeed = parseDraftNumber('Max speed', safetyDraft.max_speed);
    const closeAngle = parseDraftNumber('Close angle', safetyDraft.close_angle_deg);
    const openAngle = parseDraftNumber('Open angle', safetyDraft.open_angle_deg);
    const result = await apiPost<{ safety: SafetyConfig }>('/api/config/safety', {
      max_speed: maxSpeed,
      close_angle_deg: closeAngle,
      open_angle_deg: openAngle,
    });
    setSafety(result.safety);
    setSafetyDraft({
      max_speed: String(result.safety.max_speed),
      close_angle_deg: String(result.safety.close_angle_deg),
      open_angle_deg: String(result.safety.open_angle_deg),
    });
    setSafetyDraftDirty(false);
    setInfo('Safety profile saved');
    pushEvent('Safety profile updated');
  }, [pushEvent, safetyDraft.close_angle_deg, safetyDraft.max_speed, safetyDraft.open_angle_deg]);

  const runHandMotion = useCallback(
    async (action: 'open' | 'close' | 'test') => {
      await ensureControllerForHand(runHand, true);
      await apiPost(`/api/hands/${runHand}/motion`, {
        action,
        cycles: Math.max(1, Math.floor(runCycles)),
        pause: Math.max(0, Number(runPause)),
      });
      setInfo(`${runHand}: ${action} done`);
      pushEvent(`${runHand}: ${action} executed`);
      if (action === 'open') {
        setHandPoseState(runHand, 'open');
      } else if (action === 'close') {
        setHandPoseState(runHand, 'close');
      }
    },
    [ensureControllerForHand, runHand, runCycles, runPause, pushEvent, setHandPoseState]
  );

  const runSequential = useCallback(async () => {
    const rightPort = String(resolvedHandPorts.right || '').trim();
    const leftPort = String(resolvedHandPorts.left || '').trim();
    const useSplitRouting = autoRouteByHand && rightPort && leftPort && rightPort !== leftPort;

    if (useSplitRouting) {
      await ensureControllerForHand('right', true);
      await apiPost('/api/hands/right/motion', {
        action: 'test',
        cycles: Math.max(1, Math.floor(runCycles)),
        pause: Math.max(0, Number(runPause)),
      });

      await ensureControllerForHand('left', true);
      await apiPost('/api/hands/left/motion', {
        action: 'test',
        cycles: Math.max(1, Math.floor(runCycles)),
        pause: Math.max(0, Number(runPause)),
      });
    } else {
      await apiPost('/api/motion/sequential', {
        hands: ['right', 'left'],
        cycles: Math.max(1, Math.floor(runCycles)),
        pause: Math.max(0, Number(runPause)),
      });
    }

    setInfo('Sequential test complete');
    pushEvent('Sequential test complete');
  }, [autoRouteByHand, ensureControllerForHand, resolvedHandPorts.left, resolvedHandPorts.right, runCycles, runPause, pushEvent]);

  const torqueOffBoth = useCallback(async () => {
    await ensureControllerForHand('right', true);
    await apiPost('/api/hands/right/torque', { mode: 0 });
    await ensureControllerForHand('left', true);
    await apiPost('/api/hands/left/torque', { mode: 0 });
    setInfo('Torque off on both hands');
    pushEvent('Both hands torque off');
  }, [ensureControllerForHand, pushEvent]);

  const doChangeId = useCallback(async () => {
    const result = await apiPost<IdChangeResponse>('/api/id/change', {
      old_id: Math.floor(oldId),
      new_id: Math.floor(newId),
    });
    setInfo(`ID changed: ${Math.floor(oldId)} -> ${Math.floor(newId)}`);
    pushEvent(`ID changed: ${Math.floor(oldId)} -> ${Math.floor(newId)}`);
    if (result.warning) {
      setInfo(result.warning);
      pushEvent(`ID change warning: ${result.warning}`);
    }
    await probeBus(true);
  }, [oldId, newId, pushEvent, probeBus]);

  const doAutoMapForHand = useCallback(async (hand: HandName) => {
    await ensureControllerForHand(hand, true);
    await apiPost('/api/id/automap', {
      hand,
      found_ids: probeIds.length > 0 ? probeIds : undefined,
    });
    setInfo(`${hand}: auto-map executed`);
    pushEvent(`${hand}: auto-map executed`);
    await loadHand(hand);
    await probeBus(true);
  }, [ensureControllerForHand, loadHand, probeBus, probeIds, pushEvent]);

  const doAutoMap = useCallback(async () => {
    await doAutoMapForHand(setupHand);
  }, [doAutoMapForHand, setupHand]);

  const resetDetectedMotorsToZeroAndFree = useCallback(async () => {
    await ensureControllerForHand(setupHand, true);
    const payload = {
      min_id: Math.max(1, Math.floor(scanMin)),
      max_id: Math.max(Math.floor(scanMin), Math.floor(scanMax)),
    };
    const probeResult = await apiPost<{ ids: number[]; mode: string }>('/api/probe', payload);
    const ids = Array.isArray(probeResult.ids) ? probeResult.ids : [];
    setProbeIds(ids);
    setProbeMode(probeResult.mode ?? '');
    if (ids.length === 0) {
      throw new Error('No motor detected on bus. Run probe/check power+wiring first.');
    }

    const speed = Math.max(1, Math.floor(safety.max_speed));
    const moved: number[] = [];
    const moveFailures: string[] = [];
    for (const id of ids) {
      try {
        await apiPost(`/api/motors/${id}/move`, {
          target_deg: 0,
          speed,
        });
        moved.push(id);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        moveFailures.push(`ID ${id}: ${message}`);
      }
    }

    const torqueFailures: string[] = [];
    for (const id of ids) {
      try {
        await apiPost(`/api/motors/${id}/torque`, { mode: 3 });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        torqueFailures.push(`ID ${id}: ${message}`);
      }
    }

    if (moved.length === 0) {
      throw new Error(`Reset failed for all detected motors. ${moveFailures[0] ?? 'No details.'}`);
    }

    const failedCount = moveFailures.length + torqueFailures.length;
    if (failedCount > 0) {
      const firstFailure = moveFailures[0] ?? torqueFailures[0];
      setInfo(`Partial reset: ${moved.length}/${ids.length} moved to 0°, torque free attempted.`);
      pushEvent(
        `Reset to 0° + torque free partial: moved=${moved.length}/${ids.length}, failures=${failedCount}, first=${firstFailure}`
      );
      return;
    }

    setInfo(`Reset complete: ${ids.length} motors moved to 0° then torque free.`);
    pushEvent(`Reset to 0° + torque free OK: IDs ${ids.join(', ')}`);
  }, [ensureControllerForHand, pushEvent, safety.max_speed, scanMax, scanMin, setupHand]);

  const prepareFineTuneSecondStep = useCallback(() => {
    setMode('Calibration');
    setCalibrationViewMode('simple');
    setCalibFlowMode('recalibrate');
    setSimpleAutoChainEnabled(false);
    setSimpleAutoAwaitingUnplug(false);
    setSimpleAutoLastSeenId(null);
    setSimpleAutoLastProbeIds([]);
    setSimpleAutoRuntimeMessage('Fine-tune mode ready: slot-by-slot recalibration (IDs unchanged).');
    setCalibDetectedId(null);
    setCalibMotorDeg(null);
    setInfo(`${setupHand}: Step 2 ready. Use Detect/Nudge/Capture then Save + Next Slot.`);
    pushEvent(`${setupHand}: fine-tune step prepared (simple + recalibrate).`);
  }, [pushEvent, setupHand]);

  const fillGuidedIdsFromProbe = useCallback((hand: HandName) => {
    setGuidedIdSlots((prev) => {
      const next = [...prev[hand]];
      for (let idx = 0; idx < 8; idx += 1) {
        next[idx] = probeIds[idx] !== undefined ? String(probeIds[idx]) : '';
      }
      return { ...prev, [hand]: next };
    });
  }, [probeIds]);

  const clearGuidedIds = useCallback((hand: HandName) => {
    setGuidedIdSlots((prev) => ({ ...prev, [hand]: emptyIdSlots() }));
  }, []);

  const applyGuidedIdMapping = useCallback(async (hand: HandName) => {
    await ensureControllerForHand(hand, true);
    const expected = hands[hand]?.ids ?? [];
    if (expected.length !== 8) {
      throw new Error(`Expected 8 target IDs for ${hand}, got ${expected.length}`);
    }

    const slots = guidedIdSlots[hand] ?? emptyIdSlots();
    const seenOld = new Set<number>();
    const pairs: Array<{ old_id: number; new_id: number }> = [];

    for (let idx = 0; idx < expected.length; idx += 1) {
      const raw = String(slots[idx] ?? '').trim();
      if (!raw) {
        continue;
      }
      const oldId = Number.parseInt(raw, 10);
      if (!Number.isFinite(oldId) || oldId < 1 || oldId > 253) {
        throw new Error(`Invalid current ID at slot ${idx + 1}: ${raw}`);
      }
      if (seenOld.has(oldId)) {
        throw new Error(`Duplicate current ID in guided mapping: ${oldId}`);
      }
      seenOld.add(oldId);

      const newId = Number(expected[idx]);
      if (oldId !== newId) {
        pairs.push({ old_id: oldId, new_id: newId });
      }
    }

    if (pairs.length === 0) {
      setInfo(`${hand}: no ID change needed`);
      pushEvent(`${hand}: guided ID mapping skipped (already aligned)`);
      return;
    }

    await apiPost('/api/id/mapping', { pairs });
    setInfo(`${hand}: applied ${pairs.length} ID change(s)`);
    pushEvent(`${hand}: guided ID mapping applied (${pairs.length} changes)`);
    await probeBus(true);
    await loadHand(hand);
  }, [ensureControllerForHand, guidedIdSlots, hands, loadHand, probeBus, pushEvent]);

  const selectedSlotTargetId = Number(hands[setupHand]?.ids?.[calibSlot] ?? 0);
  const selectedSlotMiddle = Number(hands[setupHand]?.middle_pos_deg?.[calibSlot] ?? 0);
  const calibrationMotorId = Number.isFinite(calibDetectedId) && (calibDetectedId ?? 0) > 0
    ? Number(calibDetectedId)
    : (Number.isFinite(selectedSlotTargetId) && selectedSlotTargetId > 0 ? selectedSlotTargetId : 0);

  const selectCalibrationSlot = useCallback((slot: number) => {
    const next = Math.max(0, Math.min(7, Math.floor(slot)));
    setCalibSlot(next);
    setCalibDetectedId(null);
    setCalibMotorDeg(null);
  }, []);

  const markCalibrationSlotDone = useCallback((hand: HandName, slot: number, done: boolean) => {
    const safeSlot = Math.max(0, Math.min(7, Math.floor(slot)));
    setCalibProgressByHand((prev) => {
      const list = [...(prev[hand] ?? emptyCalibrationProgress())];
      list[safeSlot] = done;
      return { ...prev, [hand]: list };
    });
  }, []);

  const resetCalibrationProgress = useCallback((hand: HandName) => {
    setCalibProgressByHand((prev) => ({ ...prev, [hand]: emptyCalibrationProgress() }));
  }, []);

  const moveCalibrationSlot = useCallback((delta: number) => {
    const next = (calibSlot + delta + 8) % 8;
    selectCalibrationSlot(next);
  }, [calibSlot, selectCalibrationSlot]);

  const updateDraftMiddleAtSlot = useCallback((hand: HandName, slot: number, valueDeg: number) => {
    const fallback = toNumberArray(hands[hand]?.middle_pos_deg);
    const mids = parseListWithFallback(handDraft[hand]?.middleText ?? '', 8, 'float', fallback);
    mids[slot] = Number(valueDeg.toFixed(3));

    setHandDraft((prev) => ({
      ...prev,
      [hand]: {
        ...prev[hand],
        middleText: numbersToText(mids),
      },
    }));
    setHands((prev) => ({
      ...prev,
      [hand]: {
        ...prev[hand],
        middle_pos_deg: mids,
      },
    }));
  }, [handDraft, hands]);

  const probeSingleCalibrationMotor = useCallback(async () => {
    await ensureControllerForHand(setupHand, true);
    const payload = {
      min_id: Math.max(1, Math.floor(scanMin)),
      max_id: Math.max(Math.floor(scanMin), Math.floor(scanMax)),
    };
    const result = await apiPost<{ ids: number[]; mode: string }>('/api/probe', payload);
    const ids = Array.isArray(result.ids) ? result.ids : [];
    setProbeIds(ids);
    setProbeMode(result.mode ?? '');
    setSimpleAutoLastProbeIds(ids);

    if (ids.length === 0) {
      setSimpleAutoRuntimeMessage('No motor detected. Plug exactly one motor on the bus.');
      throw new Error('No motor detected. Plug one motor and retry.');
    }
    if (ids.length > 1) {
      setSimpleAutoRuntimeMessage(`Multiple motors detected (${ids.join(', ')}). Keep only one connected.`);
      throw new Error(`Multiple motors detected (${ids.join(', ')}). Plug only one motor for guided calibration.`);
    }

    const id = Number(ids[0]);
    setCalibDetectedId(id);
    const pos = await apiGet<{ id: number; deg: number }>(`/api/motors/${id}/position`);
    setCalibMotorDeg(Number(pos.deg));
    setSimpleAutoRuntimeMessage(`Detected ID ${id}. Ready to assign/capture.`);
    setInfo(`Calibration motor detected: ID ${id}`);
    pushEvent(`Calibration detect: ID ${id} at ${Number(pos.deg).toFixed(2)}°`);
  }, [ensureControllerForHand, pushEvent, scanMax, scanMin, setupHand]);

  const refreshCalibrationMotorPos = useCallback(async () => {
    if (!calibrationMotorId || calibrationMotorId <= 0) {
      throw new Error('No calibration motor selected. Detect one first.');
    }
    await ensureControllerForHand(setupHand, true);
    const pos = await apiGet<{ id: number; deg: number }>(`/api/motors/${calibrationMotorId}/position`);
    const deg = Number(pos.deg);
    setCalibMotorDeg(deg);
    setInfo(`Motor ${calibrationMotorId}: ${deg.toFixed(2)}°`);
    return deg;
  }, [calibrationMotorId, ensureControllerForHand, setupHand]);

  const setCalibrationMotorTorque = useCallback(async (modeValue: number) => {
    if (!calibrationMotorId || calibrationMotorId <= 0) {
      throw new Error('No calibration motor selected. Detect one first.');
    }
    await ensureControllerForHand(setupHand, true);
    await apiPost(`/api/motors/${calibrationMotorId}/torque`, { mode: modeValue });
    setInfo(`Motor ${calibrationMotorId}: torque mode ${modeValue}`);
    pushEvent(`Motor ${calibrationMotorId}: torque mode ${modeValue}`);
  }, [calibrationMotorId, ensureControllerForHand, pushEvent, setupHand]);

  const moveCalibrationMotorAbs = useCallback(async (targetDeg: number) => {
    if (!calibrationMotorId || calibrationMotorId <= 0) {
      throw new Error('No calibration motor selected. Detect one first.');
    }
    await ensureControllerForHand(setupHand, true);
    const target = clampHardwareDeg(targetDeg);
    await apiPost(`/api/motors/${calibrationMotorId}/move`, {
      target_deg: target,
      speed: Math.max(1, Math.floor(safety.max_speed)),
    });
    setCalibMotorDeg(target);
    setInfo(`Motor ${calibrationMotorId} -> ${target.toFixed(1)}°`);
    pushEvent(`Motor ${calibrationMotorId} moved to ${target.toFixed(1)}°`);
  }, [calibrationMotorId, ensureControllerForHand, pushEvent, safety.max_speed, setupHand]);

  const nudgeCalibrationMotor = useCallback(async (deltaDeg: number) => {
    const baseline = Number.isFinite(calibMotorDeg) ? Number(calibMotorDeg) : await refreshCalibrationMotorPos();
    await moveCalibrationMotorAbs(baseline + deltaDeg);
  }, [calibMotorDeg, moveCalibrationMotorAbs, refreshCalibrationMotorPos]);

  const assignCalibrationIdToSlot = useCallback(async () => {
    const oldIdValue = Number(calibDetectedId ?? 0);
    const targetIdValue = Number(selectedSlotTargetId);
    if (!oldIdValue || oldIdValue <= 0) {
      throw new Error('No detected motor ID. Click "Detect One Motor" first.');
    }
    if (!targetIdValue || targetIdValue <= 0) {
      throw new Error('Target slot ID is invalid.');
    }

    await ensureControllerForHand(setupHand, true);
    if (oldIdValue === targetIdValue) {
      setInfo(`ID ${oldIdValue} already matches slot target.`);
      pushEvent(`Calibration slot ${calibSlot + 1}: ID already ${oldIdValue}`);
      return;
    }

    const idResult = await apiPost<IdChangeResponse>('/api/id/change', { old_id: oldIdValue, new_id: targetIdValue });
    if (idResult.warning) {
      throw new Error(`${idResult.warning} Keep only one motor connected.`);
    }
    setCalibDetectedId(targetIdValue);
    setInfo(`ID changed ${oldIdValue} -> ${targetIdValue}`);
    pushEvent(`Calibration slot ${calibSlot + 1}: ID ${oldIdValue} -> ${targetIdValue}`);
    await probeBus(true);
  }, [calibDetectedId, calibSlot, ensureControllerForHand, pushEvent, selectedSlotTargetId, probeBus, setupHand]);

  const captureCalibrationMiddle = useCallback(async () => {
    if (!calibrationMotorId || calibrationMotorId <= 0) {
      throw new Error('No calibration motor selected.');
    }
    await ensureControllerForHand(setupHand, true);
    const pos = await apiGet<{ id: number; deg: number }>(`/api/motors/${calibrationMotorId}/position`);
    const deg = Number(pos.deg);
    setCalibMotorDeg(deg);
    updateDraftMiddleAtSlot(setupHand, calibSlot, deg);
    markCalibrationSlotDone(setupHand, calibSlot, true);
    setInfo(`Captured middle for slot ${calibSlot + 1}: ${deg.toFixed(2)}°`);
    pushEvent(`${setupHand} slot ${calibSlot + 1}: middle captured at ${deg.toFixed(2)}°`);
  }, [calibSlot, calibrationMotorId, ensureControllerForHand, markCalibrationSlotDone, pushEvent, setupHand, updateDraftMiddleAtSlot]);

  const saveCalibrationAndNext = useCallback(async () => {
    await saveHand(setupHand);
    await loadHand(setupHand);
    markCalibrationSlotDone(setupHand, calibSlot, true);
    const next = (calibSlot + 1) % 8;
    selectCalibrationSlot(next);
    setInfo(`${setupHand}: slot ${calibSlot + 1} saved. Move to slot ${next + 1}.`);
  }, [calibSlot, loadHand, markCalibrationSlotDone, saveHand, selectCalibrationSlot, setupHand]);

  const stopSimpleAutoChain = useCallback(() => {
    setSimpleAutoChainEnabled(false);
    setSimpleAutoAwaitingUnplug(false);
    setSimpleAutoLastSeenId(null);
    setSimpleAutoLastProbeIds([]);
    setSimpleAutoRuntimeMessage('Auto-chain paused.');
    setInfo('Simple auto-chain stopped');
  }, []);

  const runSimpleAutoStep = useCallback(async (detectedIdHint?: number) => {
    const hand = setupHand;
    const slot = calibSlot;
    const targetIdValue = Number(hands[hand]?.ids?.[slot] ?? 0);
    const currentProgress = calibProgressByHand[hand] ?? emptyCalibrationProgress();
    const currentDoneCount = currentProgress.filter(Boolean).length;
    const doneAfterThisStep = currentDoneCount + (currentProgress[slot] ? 0 : 1);
    await ensureControllerForHand(hand, true);

    let detectedId = Number(detectedIdHint ?? 0);
    if (!Number.isFinite(detectedId) || detectedId <= 0) {
      const payload = {
        min_id: Math.max(1, Math.floor(scanMin)),
        max_id: Math.max(Math.floor(scanMin), Math.floor(scanMax)),
      };
      const probeResult = await apiPost<{ ids: number[]; mode: string }>('/api/probe', payload);
      const ids = Array.isArray(probeResult.ids) ? probeResult.ids : [];
      setProbeIds(ids);
      setProbeMode(probeResult.mode ?? '');
      setSimpleAutoLastProbeIds(ids);

      if (ids.length === 0) {
        setSimpleAutoRuntimeMessage('No motor detected. Plug exactly one motor.');
        throw new Error('No motor detected. Plug one motor and retry.');
      }
      if (ids.length > 1) {
        setSimpleAutoRuntimeMessage(`Multiple motors detected (${ids.join(', ')}). Keep one motor only.`);
        throw new Error(`Multiple motors detected (${ids.join(', ')}). Keep only one motor connected.`);
      }
      detectedId = Number(ids[0]);
    }

    setCalibDetectedId(detectedId);

    if (calibFlowMode === 'new' && targetIdValue > 0 && detectedId !== targetIdValue) {
      const idResult = await apiPost<IdChangeResponse>('/api/id/change', { old_id: detectedId, new_id: targetIdValue });
      if (idResult.warning) {
        throw new Error(`${idResult.warning} Keep only one motor connected.`);
      }
      pushEvent(`Simple auto: ID ${detectedId} -> ${targetIdValue}`);
      detectedId = targetIdValue;
      setCalibDetectedId(detectedId);
    }

    const pos = await apiGet<{ id: number; deg: number }>(`/api/motors/${detectedId}/position`);
    const deg = Number(pos.deg);
    setCalibMotorDeg(deg);

    const fallbackIds = toNumberArray(hands[hand]?.ids);
    const ids = parseListWithFallback(handDraft[hand]?.idsText ?? '', 8, 'int', fallbackIds);
    const fallbackMids = toNumberArray(hands[hand]?.middle_pos_deg);
    const mids = parseListWithFallback(handDraft[hand]?.middleText ?? '', 8, 'float', fallbackMids);
    if (calibFlowMode === 'new' && slot >= 0 && slot < ids.length) {
      // Persist the effective motor ID for this slot (after optional ID remap).
      ids[slot] = detectedId;
    }
    mids[slot] = Number(deg.toFixed(3));
    const motor_direction = normalizeMotorDirections(hands[hand]?.motor_direction);

    const resultCfg = await apiPut<HandConfig>(`/api/hands/${hand}`, {
      ids,
      middle_pos_deg: mids,
      motor_direction,
    });
    syncHandState(hand, resultCfg);

    markCalibrationSlotDone(hand, slot, true);
    if (doneAfterThisStep >= 8) {
      setSimpleAutoChainEnabled(false);
      setSimpleAutoAwaitingUnplug(false);
      setSimpleAutoLastSeenId(null);
      setSimpleAutoRuntimeMessage(`Calibration complete for ${hand}: 8/8 slots saved.`);
      setInfo(`Simple auto: ${hand} complete (8/8), saved to config.`);
      pushEvent(`Simple auto ${hand}: completed 8/8 and saved.`);
      return;
    }

    setSimpleAutoAwaitingUnplug(true);
    setSimpleAutoLastSeenId(detectedId);

    const next = (slot + 1) % 8;
    selectCalibrationSlot(next);
    setSimpleAutoRuntimeMessage(`Slot ${slot + 1} done (ID ${detectedId}). Unplug it, then plug next motor.`);
    setInfo(`Simple auto: slot ${slot + 1} saved (ID ${detectedId}, ${deg.toFixed(2)}°). Plug next motor.`);
    pushEvent(`Simple auto ${hand} slot ${slot + 1}: ID ${detectedId}, middle ${deg.toFixed(2)}°`);
  }, [
    calibProgressByHand,
    ensureControllerForHand,
    calibFlowMode,
    calibSlot,
    handDraft,
    hands,
    markCalibrationSlotDone,
    pushEvent,
    scanMax,
    scanMin,
    selectCalibrationSlot,
    setupHand,
    syncHandState,
  ]);

  useEffect(() => {
    if (mode !== 'Calibration' || calibrationViewMode !== 'simple' || !simpleAutoChainEnabled || !connected) {
      return undefined;
    }

    let cancelled = false;
    const tick = async () => {
      if (cancelled || simpleAutoTickBusyRef.current) {
        return;
      }
      simpleAutoTickBusyRef.current = true;
      try {
        await ensureControllerForHand(setupHand, true);
        const payload = {
          min_id: Math.max(1, Math.floor(scanMin)),
          max_id: Math.max(Math.floor(scanMin), Math.floor(scanMax)),
        };
        const probeResult = await apiPost<{ ids: number[]; mode: string }>('/api/probe', payload);
        const ids = Array.isArray(probeResult.ids) ? probeResult.ids : [];
        setProbeIds(ids);
        setProbeMode(probeResult.mode ?? '');
        setSimpleAutoLastProbeIds(ids);

        if (simpleAutoAwaitingUnplug) {
          const removed = ids.length === 0 || (simpleAutoLastSeenId !== null && !ids.includes(simpleAutoLastSeenId));
          if (removed) {
            setSimpleAutoAwaitingUnplug(false);
            setSimpleAutoLastSeenId(null);
            setSimpleAutoRuntimeMessage('Previous motor removed. Plug next motor.');
            setInfo('Motor unplug detected. Plug next motor to continue.');
            pushEvent('Simple auto: ready for next motor');
          } else {
            setSimpleAutoRuntimeMessage(`Waiting unplug of ID ${simpleAutoLastSeenId ?? '?'} (still detected: ${ids.join(', ') || 'none'})`);
          }
          return;
        }

        if (ids.length === 1) {
          await runSimpleAutoStep(Number(ids[0]));
          return;
        }
        if (ids.length === 0) {
          setSimpleAutoRuntimeMessage('No motor detected. Plug one motor to continue.');
          return;
        }
        setSimpleAutoRuntimeMessage(`Detected ${ids.length} motors (${ids.join(', ')}). Keep only one motor connected.`);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setSimpleAutoRuntimeMessage(message);
        if (!message.toLowerCase().includes('no motor detected')) {
          pushEvent(`Simple auto warning: ${message}`);
        }
      } finally {
        simpleAutoTickBusyRef.current = false;
      }
    };

    void tick();
    const timer = window.setInterval(() => {
      void tick();
    }, 1600);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [
    calibrationViewMode,
    connected,
    ensureControllerForHand,
    mode,
    pushEvent,
    runSimpleAutoStep,
    scanMax,
    scanMin,
    setupHand,
    simpleAutoAwaitingUnplug,
    simpleAutoChainEnabled,
    simpleAutoLastSeenId,
  ]);

  const runFingerMotion = useCallback(
    async (hand: HandName, fingerIndex: number, state: FingerState) => {
      const desiredState: FingerState = state === 'open' ? 'open' : state === 'close' ? 'close' : 'middle';
      const close = desiredState === 'open' ? openCommandDeg : desiredState === 'close' ? closeCommandDeg : 0;
      const side = 0;
      const speed = Math.max(1, Math.floor(safety.max_speed));
      const routedPort = splitRoutingActive ? String(resolvedHandPorts[hand] || '').trim() : '';
      if (routedPort) {
        await apiPost(`/api/hands/${hand}/finger/${fingerIndex}/vector`, {
          close_deg: close,
          side_deg: side,
          speed,
          port: routedPort,
          baudrate,
          timeout: timeoutSec,
        });
      } else {
        await ensureControllerForHand(hand, true);
        await apiPost(`/api/hands/${hand}/finger/${fingerIndex}/vector`, {
          close_deg: close,
          side_deg: side,
          speed,
        });
      }

      setPairCloseByHand((prev) => {
        const next = [...(prev[hand] ?? [0, 0, 0, 0])];
        next[fingerIndex] = close;
        return { ...prev, [hand]: next };
      });
      setPairSideByHand((prev) => {
        const next = [...(prev[hand] ?? [0, 0, 0, 0])];
        next[fingerIndex] = side;
        return { ...prev, [hand]: next };
      });
      const mapped = pairTargetsFromCloseSide(hands[hand], fingerIndex, close, side);
      const ids = hands[hand]?.ids ?? [];
      const base = fingerIndex * 2;
      const idA = Number(ids[base]);
      const idB = Number(ids[base + 1]);
      if (Number.isFinite(idA) && idA > 0 && Number.isFinite(idB) && idB > 0) {
        setMotorDegrees((prev) => ({
          ...prev,
          [hand]: {
            ...(prev[hand] ?? {}),
            [idA]: mapped.targetA,
            [idB]: mapped.targetB,
          },
        }));
      }

      setFingerStates((prev) => {
        const nextList = [...prev[hand]];
        nextList[fingerIndex] = desiredState;
        return { ...prev, [hand]: nextList };
      });

      logFrontendDebug('finger_motion', {
        hand,
        fingerIndex,
        state: desiredState,
        routedPort: routedPort || null,
      });
      setInfo(`${hand}: ${fingerIndex + 1} -> ${desiredState}`);
      pushEvent(`${hand}: finger ${fingerIndex + 1} set to ${desiredState}`);
    },
    [
      baudrate,
      closeCommandDeg,
      ensureControllerForHand,
      hands,
      logFrontendDebug,
      openCommandDeg,
      pushEvent,
      resolvedHandPorts,
      safety.max_speed,
      splitRoutingActive,
      timeoutSec,
    ]
  );

  const sendFingerVector = useCallback(
    async (hand: HandName, fingerIndex: number, closeDeg: number, sideDeg: number, speedOverride?: number) => {
      if (fingerIndex < 0 || fingerIndex > 3) {
        return;
      }

      const close = clampMotorDeg(closeDeg);
      const side = clampSideDeg(sideDeg);
      setPairCloseByHand((prev) => {
        const next = [...(prev[hand] ?? [0, 0, 0, 0])];
        next[fingerIndex] = close;
        return { ...prev, [hand]: next };
      });
      setPairSideByHand((prev) => {
        const next = [...(prev[hand] ?? [0, 0, 0, 0])];
        next[fingerIndex] = side;
        return { ...prev, [hand]: next };
      });

      const mapped = pairTargetsFromCloseSide(hands[hand], fingerIndex, close, side);
      const ids = hands[hand]?.ids ?? [];
      const base = fingerIndex * 2;
      const idA = Number(ids[base]);
      const idB = Number(ids[base + 1]);
      if (Number.isFinite(idA) && idA > 0 && Number.isFinite(idB) && idB > 0) {
        setMotorDegrees((prev) => ({
          ...prev,
          [hand]: {
            ...(prev[hand] ?? {}),
            [idA]: mapped.targetA,
            [idB]: mapped.targetB,
          },
        }));
      }

      const pose = fingerStateFromCloseDeg(close, openCommandDeg, closeCommandDeg);
      setFingerStates((prev) => {
        const next = [...(prev[hand] ?? defaultFingerStates())];
        next[fingerIndex] = pose;
        return { ...prev, [hand]: next };
      });

      const speed = Math.max(1, Math.floor(speedOverride ?? safety.max_speed));
      const routedPort = splitRoutingActive ? String(resolvedHandPorts[hand] || '').trim() : '';
      const startedAt = performance.now();
      if (routedPort) {
        await apiPost(`/api/hands/${hand}/finger/${fingerIndex}/vector`, {
          close_deg: close,
          side_deg: side,
          speed,
          port: routedPort,
          baudrate,
          timeout: timeoutSec,
        });
      } else {
        await ensureControllerForHand(hand, true);
        await apiPost(`/api/hands/${hand}/finger/${fingerIndex}/vector`, {
          close_deg: close,
          side_deg: side,
          speed,
        });
      }
      logFrontendDebug('finger_vector', {
        hand,
        fingerIndex,
        routedPort: routedPort || null,
        elapsedMs: Math.round(performance.now() - startedAt),
      });
    },
    [baudrate, closeCommandDeg, ensureControllerForHand, hands, logFrontendDebug, openCommandDeg, resolvedHandPorts, safety.max_speed, splitRoutingActive, timeoutSec]
  );

  const buildHandVectorBatchState = useCallback(
    (hand: HandName, vectors: Array<{ close: number; side: number }>) => {
      const nextClose = [0, 0, 0, 0];
      const nextSide = [0, 0, 0, 0];
      const ids = hands[hand]?.ids ?? [];
      const nextMotorDeg: Record<number, number> = {};
      const nextStates = [...(fingerStates[hand] ?? defaultFingerStates())];
      const payload: Array<{ finger_index: number; close_deg: number; side_deg: number }> = [];

      for (let fingerIndex = 0; fingerIndex < 4; fingerIndex += 1) {
        const raw = vectors[fingerIndex] ?? { close: 0, side: 0 };
        const close = clampMotorDeg(Number(raw.close) || 0);
        const side = clampSideDeg(Number(raw.side) || 0);
        nextClose[fingerIndex] = close;
        nextSide[fingerIndex] = side;
        payload.push({ finger_index: fingerIndex, close_deg: close, side_deg: side });

        const mapped = pairTargetsFromCloseSide(hands[hand], fingerIndex, close, side);
        const base = fingerIndex * 2;
        const idA = Number(ids[base]);
        const idB = Number(ids[base + 1]);
        if (Number.isFinite(idA) && idA > 0) {
          nextMotorDeg[idA] = mapped.targetA;
        }
        if (Number.isFinite(idB) && idB > 0) {
          nextMotorDeg[idB] = mapped.targetB;
        }

        nextStates[fingerIndex] = fingerStateFromCloseDeg(close, openCommandDeg, closeCommandDeg);
      }

      return {
        nextClose,
        nextSide,
        nextMotorDeg,
        nextStates,
        payload,
      };
    },
    [closeCommandDeg, fingerStates, hands, openCommandDeg]
  );

  const applyHandVectorBatchState = useCallback((hand: HandName, vectors: Array<{ close: number; side: number }>) => {
    const prepared = buildHandVectorBatchState(hand, vectors);
    setPairCloseByHand((prev) => ({ ...prev, [hand]: prepared.nextClose }));
    setPairSideByHand((prev) => ({ ...prev, [hand]: prepared.nextSide }));
    setMotorDegrees((prev) => ({
      ...prev,
      [hand]: {
        ...(prev[hand] ?? {}),
        ...prepared.nextMotorDeg,
      },
    }));
    setFingerStates((prev) => ({ ...prev, [hand]: prepared.nextStates }));
    return prepared.payload;
  }, [buildHandVectorBatchState]);

  const sendHandMotorTargets = useCallback(
    async (hand: HandName, targetsDeg: number[], speedOverride?: number) => {
      if (!Array.isArray(targetsDeg) || targetsDeg.length < 8) {
        return;
      }

      const ids = hands[hand]?.ids ?? [];
      const nextTargets = targetsDeg.slice(0, 8).map((value) => clampHardwareDeg(Number(value) || 0));
      const nextMotorDeg: Record<number, number> = {};
      const nextClose = [0, 0, 0, 0];
      const nextSide = [0, 0, 0, 0];
      const nextStates = [...(fingerStates[hand] ?? defaultFingerStates())];

      for (let pairIndex = 0; pairIndex < 4; pairIndex += 1) {
        const base = pairIndex * 2;
        const idA = Number(ids[base]);
        const idB = Number(ids[base + 1]);
        const targetA = nextTargets[base] ?? 0;
        const targetB = nextTargets[base + 1] ?? 0;
        if (Number.isFinite(idA) && idA > 0) {
          nextMotorDeg[idA] = targetA;
        }
        if (Number.isFinite(idB) && idB > 0) {
          nextMotorDeg[idB] = targetB;
        }

        const recovered = closeSideFromPairTargets(hands[hand], pairIndex, targetA, targetB);
        nextClose[pairIndex] = recovered.close;
        nextSide[pairIndex] = recovered.side;
        nextStates[pairIndex] = fingerStateFromCloseDeg(recovered.close, openCommandDeg, closeCommandDeg);
      }

      setPairCloseByHand((prev) => ({ ...prev, [hand]: nextClose }));
      setPairSideByHand((prev) => ({ ...prev, [hand]: nextSide }));
      setMotorDegrees((prev) => ({
        ...prev,
        [hand]: {
          ...(prev[hand] ?? {}),
          ...nextMotorDeg,
        },
      }));
      setFingerStates((prev) => ({ ...prev, [hand]: nextStates }));

      const speed = Math.max(1, Math.floor(speedOverride ?? safety.max_speed));
      const routedPort = splitRoutingActive ? String(resolvedHandPorts[hand] || '').trim() : '';
      const startedAt = performance.now();
      if (routedPort) {
        await apiPost(`/api/hands/${hand}/motor-targets`, {
          target_deg: nextTargets,
          speed,
          port: routedPort,
          baudrate,
          timeout: timeoutSec,
        });
      } else {
        await ensureControllerForHand(hand, true);
        await apiPost(`/api/hands/${hand}/motor-targets`, {
          target_deg: nextTargets,
          speed,
        });
      }
      logFrontendDebug('hand_motor_targets', {
        hand,
        routedPort: routedPort || null,
        speed,
        elapsedMs: Math.round(performance.now() - startedAt),
      });
    },
    [baudrate, closeCommandDeg, ensureControllerForHand, fingerStates, hands, logFrontendDebug, openCommandDeg, resolvedHandPorts, safety.max_speed, splitRoutingActive, timeoutSec]
  );

  const sendHandVectorBatch = useCallback(
    async (hand: HandName, vectors: Array<{ close: number; side: number }>, speedOverride?: number) => {
      if (!Array.isArray(vectors) || vectors.length === 0) {
        return;
      }

      const payload = applyHandVectorBatchState(hand, vectors);
      const speed = Math.max(1, Math.floor(speedOverride ?? safety.max_speed));
      const routedPort = splitRoutingActive ? String(resolvedHandPorts[hand] || '').trim() : '';
      const startedAt = performance.now();
      if (routedPort) {
        await apiPost(`/api/hands/${hand}/vector-batch`, {
          vectors: payload,
          speed,
          port: routedPort,
          baudrate,
          timeout: timeoutSec,
        });
      } else {
        await ensureControllerForHand(hand, true);
        await apiPost(`/api/hands/${hand}/vector-batch`, {
          vectors: payload,
          speed,
        });
      }
      logFrontendDebug('hand_vector_batch', {
        hand,
        routedPort: routedPort || null,
        speed,
        elapsedMs: Math.round(performance.now() - startedAt),
      });
    },
    [applyHandVectorBatchState, baudrate, ensureControllerForHand, logFrontendDebug, resolvedHandPorts, safety.max_speed, splitRoutingActive, timeoutSec]
  );

  const resolvePoseTrainingTargets = useCallback(
    (hand: HandName, outputs: NormalizedFingerCommand[]) => {
      const vectorTargetsDeg = [0, 1, 2, 3].map((fingerIndex) => {
        const output = outputs[fingerIndex] ?? { close: 0.5, side: 0 };
        return {
          close: closeDegFromNormalizedPose(output.close, openCommandDeg, closeCommandDeg),
          side: clampSideDeg((Number(output.side) || 0) * TRAINING_SIDE_PRESET_DEG),
        };
      });

      const motorTargetsDeg: number[] = [];
      for (let fingerIndex = 0; fingerIndex < 4; fingerIndex += 1) {
        const output = outputs[fingerIndex] ?? { close: 0.5, side: 0 };
        const mapped = resolveTrainingLateralPairTargets(
          hands[hand],
          fingerIndex,
          Number(output.close) || 0,
          Number(output.side) || 0,
          openCommandDeg
        ) ?? pairTargetsFromCloseSide(
          hands[hand],
          fingerIndex,
          vectorTargetsDeg[fingerIndex].close,
          vectorTargetsDeg[fingerIndex].side
        );
        motorTargetsDeg.push(mapped.targetA, mapped.targetB);
      }

      return {
        vectorTargetsDeg,
        motorTargetsDeg,
        motorIds: toNumberArray(hands[hand]?.ids).slice(0, 8),
      };
    },
    [closeCommandDeg, hands, openCommandDeg]
  );

  const previewTrainingPoseOnRealHand = useCallback(
    async (hand: HandName, outputs: NormalizedFingerCommand[]) => {
      if (!connected) {
        throw new Error('Controller not connected');
      }
      const resolved = resolvePoseTrainingTargets(hand, outputs);
      const motorIds = Array.isArray(resolved.motorIds)
        ? resolved.motorIds.map((value) => Number(value)).filter((value) => Number.isFinite(value) && value > 0)
        : [];
      if (motorIds.length !== 8 || resolved.motorTargetsDeg.length !== 8) {
        throw new Error(`Main ${hand}: impossible de resoudre 8 moteurs pour la preview`);
      }

      setPairCloseByHand((prev) => ({
        ...prev,
        [hand]: resolved.vectorTargetsDeg.map((entry) => Number(entry.close) || 0),
      }));
      setPairSideByHand((prev) => ({
        ...prev,
        [hand]: resolved.vectorTargetsDeg.map((entry) => Number(entry.side) || 0),
      }));
      setFingerStates((prev) => ({
        ...prev,
        [hand]: resolved.vectorTargetsDeg.map((entry) =>
          fingerStateFromCloseDeg(Number(entry.close) || 0, openCommandDeg, closeCommandDeg)
        ) as FingerState[],
      }));
      setMotorDegrees((prev) => {
        const nextHandDegrees: Record<number, number> = { ...(prev[hand] ?? {}) };
        motorIds.forEach((id, index) => {
          nextHandDegrees[id] = Number(resolved.motorTargetsDeg[index] ?? 0);
        });
        return {
          ...prev,
          [hand]: nextHandDegrees,
        };
      });

      const speed = Math.max(1, Math.floor(safety.max_speed));
      const routedPort = splitRoutingActive ? String(resolvedHandPorts[hand] || '').trim() : '';
      if (routedPort) {
        await apiPost(`/api/hands/${hand}/motor-targets`, {
          target_deg: resolved.motorTargetsDeg,
          speed,
          port: routedPort,
          baudrate,
          timeout: timeoutSec,
        });
      } else {
        await ensureControllerForHand(hand, true);
        await apiPost(`/api/hands/${hand}/motor-targets`, {
          target_deg: resolved.motorTargetsDeg,
          speed,
        });
      }
      setInfo(`${hand}: preview pose envoyee sur la main reelle`);
      pushEvent(`${hand}: training pose preview sent to real hand`);
    },
    [baudrate, closeCommandDeg, connected, ensureControllerForHand, openCommandDeg, pushEvent, resolvePoseTrainingTargets, resolvedHandPorts, safety.max_speed, splitRoutingActive, timeoutSec]
  );

  const sendDualHandVectorBatch = useCallback(
    async (
      leftVectors: Array<{ close: number; side: number }>,
      rightVectors: Array<{ close: number; side: number }>,
      speedOverride?: number
    ) => {
      const leftPayload = applyHandVectorBatchState('left', leftVectors);
      const rightPayload = applyHandVectorBatchState('right', rightVectors);
      const speed = Math.max(1, Math.floor(speedOverride ?? safety.max_speed));
      const startedAt = performance.now();
      if (splitRoutingActive) {
        await apiPost('/api/hands/vector-batch-dual', {
          left_vectors: leftPayload,
          right_vectors: rightPayload,
          left_port: String(resolvedHandPorts.left || '').trim(),
          right_port: String(resolvedHandPorts.right || '').trim(),
          baudrate,
          timeout: timeoutSec,
          speed,
        });
      } else {
        await ensureControllerForHand('left', true);
        await apiPost('/api/hands/vector-batch-dual', {
          left_vectors: leftPayload,
          right_vectors: rightPayload,
          speed,
        });
      }
      logFrontendDebug('dual_hand_vector_batch', {
        splitRoutingActive,
        leftPort: resolvedHandPorts.left || null,
        rightPort: resolvedHandPorts.right || null,
        speed,
        elapsedMs: Math.round(performance.now() - startedAt),
      });
    },
    [applyHandVectorBatchState, baudrate, ensureControllerForHand, logFrontendDebug, resolvedHandPorts.left, resolvedHandPorts.right, safety.max_speed, splitRoutingActive, timeoutSec]
  );

  const sendBridgeServoBatch = useCallback(
    async (handsTarget: HandName[], closeDeg: number) => {
      const dedup = Array.from(new Set(handsTarget));
      if (dedup.length === 0) {
        return;
      }
      const angle = Math.max(0, Math.min(180, Math.round(90 + clampMotorDeg(closeDeg))));

      if (dedup.includes('left') && dedup.includes('right')) {
        await apiPost<ArduinoExecuteActionResponse>('/api/arduino/execute-action', {
          action: 'servo',
          hand: 'both',
          angle,
        });
        return;
      }

      await Promise.all(
        dedup.map((hand) =>
          apiPost<ArduinoExecuteActionResponse>('/api/arduino/execute-action', {
            action: 'servo',
            hand,
            angle,
          })
        )
      );
    },
    []
  );

  const fetchHandPositions = useCallback(
    async (hand: HandName, noisy = false): Promise<Record<number, number>> => {
      const routedPort = splitRoutingActive ? String(resolvedHandPorts[hand] || '').trim() : '';
      const startedAt = performance.now();
      let result: HandPositionsResponse;
      if (routedPort) {
        const query = new URLSearchParams({
          port: routedPort,
          baudrate: String(baudrate),
          timeout: String(timeoutSec),
        });
        result = await apiGet<HandPositionsResponse>(`/api/hands/${hand}/positions?${query.toString()}`);
      } else {
        await ensureControllerForHand(hand, true);
        result = await apiGet<HandPositionsResponse>(`/api/hands/${hand}/positions`);
      }
      const next: Record<number, number> = {};
      for (const item of result.positions ?? []) {
        const id = Number(item.id);
        const deg = Number(item.deg);
        if (!Number.isFinite(id) || !Number.isFinite(deg)) {
          continue;
        }
        next[id] = deg;
      }
      setMotorDegrees((prev) => ({
        ...prev,
        [hand]: {
          ...(prev[hand] ?? {}),
          ...next,
        },
      }));
      const failed = Array.isArray(result.failed_ids) ? result.failed_ids : [];
      if (failed.length > 0 && noisy) {
        const warning = result.warning || `${hand}: partial telemetry read error on IDs ${failed.join(', ')}`;
        setInfo(warning);
        pushEvent(warning);
      } else if (noisy) {
        setInfo(`${hand}: motor telemetry refreshed`);
      }
      logFrontendDebug('hand_positions', {
        hand,
        routedPort: routedPort || null,
        elapsedMs: Math.round(performance.now() - startedAt),
        partial: Boolean(result.partial),
      });
      return next;
    },
    [baudrate, ensureControllerForHand, logFrontendDebug, resolvedHandPorts, splitRoutingActive, timeoutSec]
  );

  const selectMotor = useCallback(
    (hand: HandName, slot: number, motorId: number) => {
      setSelectedMotorSlot(slot);
      pushEvent(`${hand}: selected motor ${motorId} (slot ${slot + 1})`);
    },
    [pushEvent]
  );

  const moveMotorAbsolute = useCallback(
    async (hand: HandName, motorId: number, targetDeg: number) => {
      await ensureControllerForHand(hand, true);
      await apiPost(`/api/motors/${motorId}/move`, {
        target_deg: clampMotorDeg(targetDeg),
        speed: Math.max(1, Math.floor(safety.max_speed)),
      });
    },
    [ensureControllerForHand, safety.max_speed]
  );

  const scheduleMotorMove = useCallback(
    (hand: HandName, motorId: number, targetDeg: number, key: string) => {
      const clamped = clampHardwareDeg(targetDeg);
      setMotorDegrees((prev) => ({
        ...prev,
        [hand]: {
          ...(prev[hand] ?? {}),
          [motorId]: clamped,
        },
      }));

      const timerKey = `${hand}:${key}`;
      const prevTimer = motorSliderTimerRef.current[timerKey];
      if (prevTimer !== undefined) {
        window.clearTimeout(prevTimer);
      }
      motorSliderTimerRef.current[timerKey] = window.setTimeout(() => {
        void moveMotorAbsolute(hand, motorId, clamped).catch((err) => {
          const message = err instanceof Error ? err.message : String(err);
          setError(message);
          pushEvent(`Motor move failed (${motorId}): ${message}`);
        });
      }, 80);
    },
    [moveMotorAbsolute, pushEvent]
  );

  const onIndividualSliderChange = useCallback(
    (hand: HandName, slot: number, value: number) => {
      const ids = hands[hand]?.ids ?? [];
      const motorId = Number(ids[slot]);
      if (!Number.isFinite(motorId) || motorId <= 0) {
        return;
      }
      setSelectedMotorSlot(slot);
      const logical = clampMotorDeg(value);
      const hardware = motorHardwareFromLogical(hands[hand], slot, logical);
      scheduleMotorMove(hand, motorId, hardware, `ind-${slot}`);
    },
    [hands, scheduleMotorMove]
  );

  const applyPairCloseSide = useCallback(
    (hand: HandName, pairIndex: number, closeDeg: number, sideDeg: number) => {
      const ids = hands[hand]?.ids ?? [];
      const base = pairIndex * 2;
      const idA = Number(ids[base]);
      const idB = Number(ids[base + 1]);
      if (!Number.isFinite(idA) || !Number.isFinite(idB) || idA <= 0 || idB <= 0) {
        return;
      }

      const mapped = pairTargetsFromCloseSide(hands[hand], pairIndex, closeDeg, sideDeg);
      setSelectedMotorSlot(base);
      scheduleMotorMove(hand, idA, mapped.targetA, `pair-${pairIndex}-a`);
      scheduleMotorMove(hand, idB, mapped.targetB, `pair-${pairIndex}-b`);
    },
    [hands, scheduleMotorMove]
  );

  const onPairCloseSliderChange = useCallback(
    (hand: HandName, pairIndex: number, closeDeg: number) => {
      const nextClose = clampMotorDeg(closeDeg);
      setPairCloseByHand((prev) => {
        const next = [...(prev[hand] ?? [0, 0, 0, 0])];
        next[pairIndex] = nextClose;
        return { ...prev, [hand]: next };
      });
      const currentSide = Number(pairSideByHand[hand]?.[pairIndex] ?? 0);
      applyPairCloseSide(hand, pairIndex, nextClose, currentSide);
    },
    [applyPairCloseSide, pairSideByHand]
  );

  const onPairSideSliderChange = useCallback(
    (hand: HandName, pairIndex: number, sideDeg: number) => {
      const nextSide = clampSideDeg(sideDeg);
      setPairSideByHand((prev) => {
        const next = [...(prev[hand] ?? [0, 0, 0, 0])];
        next[pairIndex] = nextSide;
        return { ...prev, [hand]: next };
      });
      const currentClose = Number(pairCloseByHand[hand]?.[pairIndex] ?? 0);
      applyPairCloseSide(hand, pairIndex, currentClose, nextSide);
    },
    [applyPairCloseSide, pairCloseByHand]
  );

  const applyFingerSidePreset = useCallback(
    (hand: HandName, fingerIndex: number, sideDeg: number) => {
      const side = clampSideDeg(sideDeg);
      const close = Number(pairCloseByHand[hand]?.[fingerIndex] ?? 0);
      setPairSideByHand((prev) => {
        const next = [...(prev[hand] ?? [0, 0, 0, 0])];
        next[fingerIndex] = side;
        return { ...prev, [hand]: next };
      });
      applyPairCloseSide(hand, fingerIndex, close, side);
      setInfo(`${hand}: finger ${fingerIndex + 1} side -> ${side.toFixed(0)}°`);
      pushEvent(`${hand}: finger ${fingerIndex + 1} side -> ${side.toFixed(0)}°`);
    },
    [applyPairCloseSide, pairCloseByHand, pushEvent]
  );

  const applyCloseAll = useCallback(
    (hand: HandName, closeDeg: number) => {
      const close = clampMotorDeg(closeDeg);
      setPairCloseByHand((prev) => ({ ...prev, [hand]: [close, close, close, close] }));
      setPairSideByHand((prev) => ({ ...prev, [hand]: [0, 0, 0, 0] }));

      for (let pairIndex = 0; pairIndex < 4; pairIndex += 1) {
        applyPairCloseSide(hand, pairIndex, close, 0);
      }

      if (Math.abs(close - openCommandDeg) <= 1) {
        setHandPoseState(hand, 'open');
      } else if (Math.abs(close - closeCommandDeg) <= 1) {
        setHandPoseState(hand, 'close');
      } else {
        setHandPoseState(hand, 'middle');
      }
    },
    [applyPairCloseSide, closeCommandDeg, openCommandDeg, setHandPoseState]
  );

  const runCloseAllBatch = useCallback(
    async (handsTarget: HandName[], closeDeg: number, pose: FingerState) => {
      const close = clampMotorDeg(closeDeg);
      const vectors = [
        { close, side: 0 },
        { close, side: 0 },
        { close, side: 0 },
        { close, side: 0 },
      ];
      const speed = Math.max(1, Math.floor(safety.max_speed));
      const uniqueHands = Array.from(new Set(handsTarget));
      const activeDevice = arduinoDevices.find((d) => d.role === 'active_bridge') ?? null;
      const bridgeReady = Boolean(activeDevice?.connected);
      const startedAt = performance.now();

      // Fast path for ESP32 bridge mode (USB or Wi-Fi), no serial controller required.
      if (!connected && bridgeReady) {
        await sendBridgeServoBatch(uniqueHands, close);
      } else {
        const canUseDualBatch = (
          canUseDualControllerBatch || splitRoutingActive
        ) && uniqueHands.includes('left') && uniqueHands.includes('right');

        if (canUseDualBatch) {
          await sendDualHandVectorBatch(vectors, vectors, speed);
        } else {
          await Promise.all(uniqueHands.map((hand) => sendHandVectorBatch(hand, vectors, speed)));
        }
      }

      logFrontendDebug('close_all_batch', {
        hands: uniqueHands,
        splitRoutingActive,
        connected,
        bridgeReady,
        elapsedMs: Math.round(performance.now() - startedAt),
      });

      for (const hand of uniqueHands) {
        setHandPoseState(hand, pose);
      }

      // Refresh telemetry asynchronously after a short delay without blocking command responsiveness.
      if (connected) {
        window.setTimeout(() => {
          for (const hand of uniqueHands) {
            void fetchHandPositions(hand).catch(() => {
              // Ignore telemetry refresh errors.
            });
          }
        }, 110);
      }
    },
    [
      arduinoDevices,
      canUseDualControllerBatch,
      connected,
      fetchHandPositions,
      logFrontendDebug,
      splitRoutingActive,
      safety.max_speed,
      sendBridgeServoBatch,
      sendDualHandVectorBatch,
      sendHandVectorBatch,
      setHandPoseState,
    ]
  );

  const toggleFingerMotion = useCallback(
    async (hand: HandName, fingerIndex: number) => {
      const current = fingerStates[hand][fingerIndex] ?? 'middle';
      const next: FingerState = current === 'close' ? 'open' : 'close';
      await runFingerMotion(hand, fingerIndex, next);
    },
    [fingerStates, runFingerMotion]
  );

  const setHandMiddlePose = useCallback(
    async (hand: HandName) => {
      await ensureControllerForHand(hand, true);
      for (let idx = 0; idx < 4; idx += 1) {
        await apiPost(`/api/hands/${hand}/finger/${idx}`, { state: 'middle' });
      }
      setHandPoseState(hand, 'middle');
      setInfo(`${hand}: middle pose applied`);
      pushEvent(`${hand}: middle pose applied`);
    },
    [ensureControllerForHand, pushEvent, setHandPoseState]
  );

  const applyMiddlePoseBatch = useCallback(
    async (handsTarget: HandName[]): Promise<HandName[]> => {
      const uniqueHands = Array.from(new Set(handsTarget));
      for (const hand of uniqueHands) {
        await setHandMiddlePose(hand);
        const live = await fetchHandPositions(hand);
        const ids = hands[hand]?.ids ?? [];
        const handCfg = hands[hand];
        const pairClose = [0, 0, 0, 0];
        const pairSide = [0, 0, 0, 0];
        for (let i = 0; i < 4; i += 1) {
          const a = Number(live[Number(ids[i * 2])]);
          const b = Number(live[Number(ids[i * 2 + 1])]);
          const control = closeSideFromPairTargets(
            handCfg,
            i,
            Number.isFinite(a) ? a : 0,
            Number.isFinite(b) ? b : 0
          );
          pairClose[i] = clampMotorDeg(control.close);
          pairSide[i] = clampSideDeg(control.side);
        }
        setPairCloseByHand((prev) => ({ ...prev, [hand]: pairClose }));
        setPairSideByHand((prev) => ({ ...prev, [hand]: pairSide }));
      }
      return uniqueHands;
    },
    [fetchHandPositions, hands, setHandMiddlePose]
  );

  const runThreeSweepTest = useCallback(async (targetHand: HandName) => {
    const wait = (ms: number) => new Promise<void>((resolve) => window.setTimeout(resolve, ms));

    for (let idx = 0; idx < 4; idx += 1) {
      await runFingerMotion(targetHand, idx, 'open');
      await wait(120);
    }
    for (let idx = 0; idx < 4; idx += 1) {
      await runFingerMotion(targetHand, idx, 'close');
      await wait(120);
    }
    for (let idx = 0; idx < 4; idx += 1) {
      await runFingerMotion(targetHand, idx, 'middle');
      await wait(100);
    }

    setInfo(`${targetHand}: finger sweep test done`);
    pushEvent(`${targetHand}: finger sweep test done`);
  }, [pushEvent, runFingerMotion]);

  const toggleThreeFullscreen = useCallback(async () => {
    const stage = threeStageRef.current;
    if (!stage) {
      return;
    }
    try {
      const docAny = document as Document & {
        webkitExitFullscreen?: () => Promise<void> | void;
        webkitFullscreenElement?: Element | null;
      };
      const stageAny = stage as HTMLElement & {
        webkitRequestFullscreen?: () => Promise<void> | void;
      };

      const fullEl = document.fullscreenElement ?? docAny.webkitFullscreenElement ?? null;
      if (fullEl && (fullEl === stage || stage.contains(fullEl))) {
        if (document.exitFullscreen) {
          await document.exitFullscreen();
        } else if (docAny.webkitExitFullscreen) {
          await docAny.webkitExitFullscreen();
        }
      } else {
        if (stage.requestFullscreen) {
          await stage.requestFullscreen();
        } else if (stageAny.webkitRequestFullscreen) {
          await stageAny.webkitRequestFullscreen();
        }
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setError(`Fullscreen failed: ${message}`);
      pushEvent(`3D fullscreen failed: ${message}`);
    }
  }, [pushEvent]);

  const runHardwareAudit = useCallback(async () => {
    const handsList = (Object.keys(auditHands) as HandName[]).filter((h) => auditHands[h]);
    if (handsList.length === 0) {
      throw new Error('Select at least one hand for audit');
    }

    const result = await apiPost<{ report_text: string; path: string }>('/api/audit', {
      hands: handsList,
      scans: Math.max(1, Math.floor(auditScans)),
    });

    setAuditReportText(result.report_text ?? '');
    setAuditReportPath(result.path ?? '');
    setInfo('Hardware audit complete');
    pushEvent('Hardware audit complete');
    await loadReports();
  }, [auditHands, auditScans, pushEvent]);

  const loadReports = useCallback(async () => {
    const result = await apiGet<{ reports: ReportMeta[] }>('/api/reports');
    setReports(result.reports ?? []);
  }, []);

  const loadReportByName = useCallback(async (name: string) => {
    const result = await apiGet<{ report: unknown; path: string }>(`/api/reports/${name}`);
    setAuditReportPath(result.path);
    setAuditReportText(JSON.stringify(result.report, null, 2));
    setMode('Diagnostics');
    pushEvent(`Report loaded: ${name}`);
  }, [pushEvent]);

  useEffect(() => {
    void runTask('bootstrap', async () => {
      try {
        const logCtx = await apiGet<{ run_dir?: string; backend_log?: string; requests_log?: string; frontend_log?: string }>(
          '/api/debug/log-context'
        );
        if (logCtx.run_dir) {
          pushEvent(`Logs run dir: ${logCtx.run_dir}`);
        }
      } catch {
        // Ignore debug log context errors.
      }
      await refreshPorts();
      await refreshState();
      await refreshArduinoDiscovery(true, 'bootstrap');
      await loadReports();
      await refreshFlashCheck();
      await refreshEsp32FirmwareWifi();
      await runPreflightCheck();
      setInfo((prev) => (prev === 'Ready' ? 'Dashboard ready' : prev));
      return true;
    });
  }, [pushEvent, refreshPorts, refreshState, refreshArduinoDiscovery, loadReports, refreshFlashCheck, refreshEsp32FirmwareWifi, runPreflightCheck, runTask]);

  useEffect(() => {
    const id = window.setInterval(() => {
      void runTask('ports_poll', async () => {
        await refreshPorts();
        return true;
      });
    }, 2000);
    return () => window.clearInterval(id);
  }, [refreshPorts, runTask]);

  useEffect(() => {
    if (mode !== 'Setup' || busy.flash_esp32) {
      return;
    }
    void refreshArduinoDiscovery(true);
    const id = window.setInterval(() => {
      void refreshArduinoDiscovery(true);
    }, 7000);
    return () => window.clearInterval(id);
  }, [busy.flash_esp32, refreshArduinoDiscovery, mode]);

  useEffect(() => {
    if (!monitorEnabled) {
      return;
    }
    const interval = Math.max(400, Math.floor(monitorIntervalMs));
    const id = window.setInterval(() => {
      void runTask('state_poll', async () => {
        await refreshState();
        return true;
      });
    }, interval);
    return () => window.clearInterval(id);
  }, [monitorEnabled, monitorIntervalMs, refreshState, runTask]);

  useEffect(() => {
    setSelectedMotorSlot(null);
  }, [threeHand]);

  useEffect(() => {
    if (mode !== '3D Control' || !connected || !motorTelemetryEnabled) {
      return;
    }
    const activeDevice = arduinoDevices.find((d) => d.role === 'active_bridge') ?? null;
    const handProfile = arduinoHandProfile?.handProfile ?? activeDevice?.handProfile ?? 'unknown';
    const motorCount = arduinoHandProfile?.motorCount ?? activeDevice?.motorCount ?? null;
    const topologyHasBothHands = arduinoDevicesSummary.leftHands > 0 && arduinoDevicesSummary.rightHands > 0;
    const pollBothHands = topologyHasBothHands || handProfile === 'both' || (handProfile === 'unknown' && (motorCount ?? 0) >= 2);
    const handsToPoll: HandName[] = pollBothHands
      ? [
        ...(resolvedHandPorts.left ? ['left' as const] : []),
        ...(resolvedHandPorts.right ? ['right' as const] : []),
      ]
      : [threeHand];
    if (handsToPoll.length === 0) {
      handsToPoll.push('left', 'right');
    }
    const interval = Math.max(200, Math.floor(motorTelemetryIntervalMs));
    let inFlight = false;

    const tick = () => {
      if (inFlight) {
        return;
      }
      inFlight = true;
      void Promise.all(
        handsToPoll.map((handToPoll) =>
          fetchHandPositions(handToPoll).catch(() => {
            // Keep UI smooth while disconnected/noisy serial, without log spam.
          })
        )
      )
        .finally(() => {
          inFlight = false;
        });
    };

    tick();
    const id = window.setInterval(tick, interval);
    return () => window.clearInterval(id);
  }, [
    mode,
    connected,
    motorTelemetryEnabled,
    motorTelemetryIntervalMs,
    threeHand,
    fetchHandPositions,
    arduinoDevices,
    arduinoHandProfile,
    arduinoDevicesSummary.leftHands,
    arduinoDevicesSummary.rightHands,
    resolvedHandPorts.left,
    resolvedHandPorts.right,
  ]);

  useEffect(() => {
    if (flashPortOverride.trim()) {
      return;
    }
    if (selectedPort !== 'AUTO') {
      setFlashPortOverride(selectedPort);
      return;
    }
    if (appState?.connected_port) {
      setFlashPortOverride(appState.connected_port);
    }
  }, [appState?.connected_port, flashPortOverride, selectedPort]);

  useEffect(() => {
    const onFullscreenChange = () => {
      const stage = threeStageRef.current;
      const docAny = document as Document & { webkitFullscreenElement?: Element | null };
      const current = document.fullscreenElement ?? docAny.webkitFullscreenElement ?? null;
      const active = Boolean(stage && current && (current === stage || stage.contains(current)));
      setThreeFullscreen(active);
    };

    document.addEventListener('fullscreenchange', onFullscreenChange);
    document.addEventListener('webkitfullscreenchange', onFullscreenChange as EventListener);
    return () => {
      document.removeEventListener('fullscreenchange', onFullscreenChange);
      document.removeEventListener('webkitfullscreenchange', onFullscreenChange as EventListener);
    };
  }, []);

  useEffect(() => {
    if (flashFqbn.trim() && flashFqbn.trim() !== 'esp32:esp32:esp32') {
      return;
    }
    const activePort = flashPortOverride.trim() || (selectedPort !== 'AUTO' ? selectedPort : appState?.connected_port || '');
    if (!activePort) {
      return;
    }
    const portInfo = ports.find((p) => p.device === activePort);
    if (!portInfo) {
      return;
    }
    if (portInfo.vid_pid.toUpperCase() === '303A:4001') {
      setFlashFqbn('esp32:esp32:esp32s3');
      pushEvent('Auto FQBN hint: set to esp32:esp32:esp32s3 for Espressif 303A:4001');
    }
  }, [ports, flashPortOverride, selectedPort, appState?.connected_port, flashFqbn, pushEvent]);

  useEffect(() => {
    if (busy.flash_esp32 || !setupAutoStartupEnabled || connected) {
      return;
    }
    const hasControllerCandidate = ports.some((p) => isSetupControllerCandidate(p.board_type));
    if (!hasControllerCandidate) {
      return;
    }
    const now = Date.now();
    if (now - setupAutoLastAttemptMsRef.current < 10_000) {
      return;
    }
    setupAutoLastAttemptMsRef.current = now;
    void runSetupAutoConnectAndProbe(true);
  }, [busy.flash_esp32, setupAutoStartupEnabled, connected, ports, runSetupAutoConnectAndProbe]);

  const selectedHandData = hands[setupHand];
  const calibProgressSlots = calibProgressByHand[setupHand] ?? emptyCalibrationProgress();
  const calibDoneCount = calibProgressSlots.filter(Boolean).length;
  const calibIsCurrentDone = Boolean(calibProgressSlots[calibSlot]);
  const calibDetectedMatchesTarget =
    calibDetectedId !== null
    && Number.isFinite(selectedSlotTargetId)
    && selectedSlotTargetId > 0
    && Number(calibDetectedId) === Number(selectedSlotTargetId);
  const calibNeedsIdAssign = calibFlowMode === 'new' && calibDetectedId !== null && !calibDetectedMatchesTarget;
  const simpleAutoStatus = simpleAutoRuntimeMessage || (
    simpleAutoAwaitingUnplug
      ? 'Slot done. Unplug this motor, then plug the next one.'
      : (simpleAutoChainEnabled ? 'Waiting for one motor to auto-calibrate.' : 'Auto-chain paused.')
  );
  const calibSlotLabel = MOTOR_SLOT_LABELS[calibSlot] ?? `Motor ${calibSlot + 1}`;
  const selectedThreeHandData = hands[threeHand];
  const selectedThreeFingerStates = fingerStates[threeHand];
  const selectedThreeMotorDegrees = motorDegrees[threeHand] ?? {};
  const selectedPairCloseValues = pairCloseByHand[threeHand] ?? [0, 0, 0, 0];
  const selectedPairSideValues = pairSideByHand[threeHand] ?? [0, 0, 0, 0];
  const threeFingerRows = useMemo(() => {
    const ids = selectedThreeHandData.ids ?? [];
    const detected = new Set(probeIds);
    return THREE_FINGER_LABELS.map((finger, idx) => {
      const pair = [ids[idx * 2], ids[idx * 2 + 1]].filter((x) => typeof x === 'number') as number[];
      const isDetected = pair.some((id) => detected.has(id));
      const close = Number(selectedPairCloseValues[idx] ?? 0);
      const side = Number(selectedPairSideValues[idx] ?? 0);
      return {
        idx,
        label: `Finger ${finger.finger} (${finger.name})`,
        pair,
        detected: isDetected,
        state: selectedThreeFingerStates[idx] ?? 'middle',
        close,
        side,
      };
    });
  }, [probeIds, selectedPairCloseValues, selectedPairSideValues, selectedThreeFingerStates, selectedThreeHandData.ids]);
  const threeMotorRows = useMemo(() => {
    return buildLiveMotorRows(selectedThreeHandData, probeIds, selectedThreeMotorDegrees);
  }, [selectedThreeHandData, probeIds, selectedThreeMotorDegrees]);
  const threePairRows = useMemo(() => {
    const ids = selectedThreeHandData.ids ?? [];
    return THREE_FINGER_LABELS.map((finger, idx) => {
      const base = idx * 2;
      const idA = Number(ids[base]);
      const idB = Number(ids[base + 1]);
      const close = Number(selectedPairCloseValues[idx] ?? 0);
      const side = Number(selectedPairSideValues[idx] ?? 0);
      const mapped = pairTargetsFromCloseSide(selectedThreeHandData, idx, close, side);
      return {
        idx,
        label: `Finger ${finger.finger} (${finger.name})`,
        ids: [idA, idB] as [number, number],
        close,
        side,
        cmdA: mapped.cmdA,
        cmdB: mapped.cmdB,
        targetA: mapped.targetA,
        targetB: mapped.targetB,
      };
    });
  }, [selectedThreeHandData, selectedPairCloseValues, selectedPairSideValues]);
  const guidedTargetIds = hands[guidedIdHand]?.ids ?? [];
  const guidedSlotValues = guidedIdSlots[guidedIdHand] ?? emptyIdSlots();
  const guidedSlotDetectedCount = guidedSlotValues.filter((x) => x.trim().length > 0).length;
  const guidedLooseParsedIds = parseIdListLoose(guidedSlotValues.join(','));
  const guidedExpectedCovered =
    guidedTargetIds.length === 8 && guidedTargetIds.every((target) => probeIds.includes(target));
  const boardType = appState?.connected_board_type ?? 'Unknown';
  const guidedStep = !connected ? 1 : probeIds.length === 0 ? 2 : 3;
  const guidedHint =
    guidedStep === 1
      ? 'Step 1: connect your controller port.'
      : guidedStep === 2
        ? 'Step 2: run Probe Servo Bus to confirm motors.'
        : 'Step 3: run quick motion test, then go to 3D Control.';
  const activeEsp32Device = arduinoDevices.find((d) => d.role === 'active_bridge') ?? null;
  const bridgeActionReady = Boolean(activeEsp32Device?.connected);
  const esp32KnownMotorCount = arduinoDevicesSummary.handCapabilities;
  const topologyHasBothHands = arduinoDevicesSummary.leftHands > 0 && arduinoDevicesSummary.rightHands > 0;
  const activeDeviceHands = activeEsp32Device?.hands ?? [];
  const activeProfileFromHands: HandProfile =
    activeDeviceHands.length >= 2
      ? 'both'
      : activeDeviceHands[0] === 'left'
        ? 'left'
        : activeDeviceHands[0] === 'right'
          ? 'right'
          : 'unknown';
  const effectiveHandProfile = arduinoHandProfile?.handProfile ?? (activeProfileFromHands !== 'unknown' ? activeProfileFromHands : activeEsp32Device?.handProfile ?? 'unknown');
  const effectiveHandProfileSource = arduinoHandProfile?.handProfileSource ?? activeEsp32Device?.handProfileSource ?? 'unknown';
  const effectiveMotorCount =
    arduinoHandProfile?.motorCount
    ?? activeEsp32Device?.motorCount
    ?? (esp32KnownMotorCount >= 2 ? 2 : esp32KnownMotorCount === 1 ? 1 : null);
  const aggregateHasLeft = arduinoDevicesSummary.leftHands > 0 || Boolean(resolvedHandPorts.left);
  const aggregateHasRight = arduinoDevicesSummary.rightHands > 0 || Boolean(resolvedHandPorts.right);
  const aggregateHandProfile: HandProfile =
    aggregateHasLeft && aggregateHasRight
      ? 'both'
      : aggregateHasLeft
        ? 'left'
        : aggregateHasRight
          ? 'right'
          : effectiveHandProfile;
  const aggregateHandProfileSource = aggregateHandProfile !== effectiveHandProfile ? 'device' : effectiveHandProfileSource;
  const aggregateMotorCount =
    aggregateHandProfile === 'both'
      ? 2
      : (aggregateHandProfile === 'left' || aggregateHandProfile === 'right')
        ? 1
        : effectiveMotorCount;
  const shouldRenderBothHands =
    aggregateHandProfile === 'both'
    || (aggregateHandProfile === 'unknown' && (aggregateMotorCount ?? 0) >= 2);
  const threeDisplayHands: HandName[] = shouldRenderBothHands
    ? ['left', 'right']
    : [aggregateHandProfile === 'left' ? 'left' : aggregateHandProfile === 'right' ? 'right' : threeHand];
  const threeActionHands = threeDisplayHands;
  const mediaPipeSingleHand = threeDisplayHands[0] ?? threeHand;
  const showExpertFeatures = !dashboardSimpleMode;
  const setupIsSimple = dashboardSimpleMode || setupViewMode === 'simple';
  const calibrationIsSimple = dashboardSimpleMode || calibrationViewMode === 'simple';

  const portsByType = useMemo(() => {
    return [...ports].sort((a, b) => a.board_type.localeCompare(b.board_type) || a.device.localeCompare(b.device));
  }, [ports]);
  const controllerPreferredPort = useMemo(() => {
    const match = portsByType.find((p) => isSetupControllerCandidate(p.board_type));
    return match?.device ?? '';
  }, [portsByType]);
  const routedActiveHandCount =
    ((resolvedHandPorts.left && connectedTargetSet.has(resolvedHandPorts.left)) ? 1 : 0)
    + ((resolvedHandPorts.right && connectedTargetSet.has(resolvedHandPorts.right)) ? 1 : 0);
  const controllersPillText = routedControllerTargets.length > 0
    ? `Controllers actifs: ${routedActiveControllerCount}/${routedControllerTargets.length}`
    : `Controllers actifs: ${connected ? 1 : 0}`;
  const routingPillText = `Routing R:${resolvedHandPorts.right || 'n/a'} · L:${resolvedHandPorts.left || 'n/a'}`;

  const SIDEBAR_ITEMS: { mode: Mode; icon: string; label: string }[] = [
    { mode: 'Setup', icon: '⚙', label: 'Setup' },
    { mode: 'Calibration', icon: '◎', label: 'Calibration' },
    { mode: '3D Control', icon: '✋', label: '3D Control' },
    { mode: 'IA Piano', icon: '🎹', label: 'IA Piano' },
    { mode: 'Entrainement IA mouvement main', icon: '🧠', label: 'IA Training' },
    { mode: 'Diagnostics', icon: '🔍', label: 'Diagnostics' },
  ];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <h1>Full Dashboard</h1>
          <p>AmazingHand</p>
        </div>

        <nav className="sidebar-nav" aria-label="Modes">
          {SIDEBAR_ITEMS.map((item) => (
            <button
              key={item.mode}
              className={`sidebar-link ${mode === item.mode ? 'active' : ''}`}
              onClick={() => setMode(item.mode)}
              type="button"
            >
              <span className="sidebar-link-icon">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-status">
          <div className="sidebar-status-row">
            <span className={`sidebar-status-dot ${connected ? 'ok' : 'off'}`} />
            {connected ? 'Connecté' : 'Déconnecté'}
          </div>
          <div className="sidebar-status-row">
            <span className={`sidebar-status-dot ${appState?.connected_port ? 'ok' : 'off'}`} />
            Bridge: {appState?.connected_port || 'N/A'}
          </div>
          <div className="sidebar-status-row">
            <span className={`sidebar-status-dot ${arduinoDevicesSummary.esp32Count > 0 ? 'ok' : 'off'}`} />
            ESP32: {arduinoDevicesSummary.esp32Count}
          </div>
          <div className="sidebar-status-row">
            <span className="sidebar-status-dot ok" />
            {shouldRenderBothHands ? 'Left + Right' : activeHand}
          </div>
          <button
            type="button"
            className="sidebar-link"
            style={{ marginTop: 4, fontSize: '0.72rem' }}
            onClick={() => setDashboardSimpleMode((prev) => !prev)}
          >
            <span className="sidebar-link-icon">{dashboardSimpleMode ? '◇' : '◆'}</span>
            {dashboardSimpleMode ? 'Mode simple' : 'Mode expert'}
          </button>
        </div>
      </aside>

      <div className="app-main">
        <header className="topbar">
          <h2>{SIDEBAR_ITEMS.find((s) => s.mode === mode)?.icon} {mode}</h2>
          <div className="status-pill-group">
            <span className={`pill ${connected ? 'ok' : 'warn'}`}>{connected ? 'Connected' : 'Disconnected'}</span>
            <span className="pill neutral">{boardType}</span>
          </div>
        </header>

        <section className="flash-zone" role="status" aria-live="polite">
          <div className="info-box">{info}</div>
          <div className={`error-box ${error ? 'show' : ''}`}>{error || 'No error'}</div>
        </section>

      {mode === 'Setup' && (
        <main className="grid">
          <section className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div>
                <h2 style={{ marginBottom: 2 }}>Connexion & Configuration</h2>
                <p style={{ margin: 0 }}>Main active : <strong>{activeHand}</strong>{shouldRenderBothHands ? ' (gauche + droite)' : ''}</p>
              </div>
              {showExpertFeatures && (
                <div className="row compact">
                  <button type="button" className={setupViewMode === 'simple' ? 'active' : 'secondary'} style={{ minHeight: 30, fontSize: '0.74rem' }} onClick={() => setSetupViewMode('simple')}>Simple</button>
                  <button type="button" className={setupViewMode === 'advanced' ? 'active' : 'secondary'} style={{ minHeight: 30, fontSize: '0.74rem' }} onClick={() => setSetupViewMode('advanced')}>Expert</button>
                </div>
              )}
            </div>
            <section className="esp32-panel">
              <div className="esp32-panel-head">
                <div>
                  <h3>ESP32 ({arduinoDevicesSummary.esp32Count} détectés)</h3>
                  <span className="inline-note" style={{ marginTop: 0 }}>
                    {arduinoDevicesSummary.handCapabilities} main(s) · Profil: {profileLabel(aggregateHandProfile)}
                  </span>
                </div>
                <button
                  type="button"
                  className="secondary"
                  onClick={() =>
                    void runTask('esp32_refresh_devices', async () => {
                      await refreshArduinoDiscovery(false, 'manual');
                      return true;
                    })
                  }
                  disabled={Boolean(busy.esp32_refresh_devices) || esp32DiscoveryLoading}
                >
                  {esp32DiscoveryLoading ? 'Scan...' : 'Refresh'}
                </button>
              </div>
              {esp32DiscoveryLoading && (
                <div className="esp32-loader-row" aria-live="polite">
                  <span className="setup-spinner" aria-hidden="true" />
                  <span className="inline-note">{esp32DiscoveryStatus}</span>
                </div>
              )}
              {arduinoDevicesWarning && <div className="inline-note warn-note">{arduinoDevicesWarning}</div>}
              {arduinoDevicesError && <div className="inline-note warn-note">{arduinoDevicesError}</div>}
              <div className="esp32-device-grid">
                {esp32DiscoveryLoading && arduinoDevices.length === 0 && (
                  <>
                    <div className="esp32-device-card loader-card" aria-hidden="true">
                      <div className="loader-line short" />
                      <div className="loader-line medium" />
                      <div className="loader-line long" />
                      <div className="loader-line medium" />
                    </div>
                    <div className="esp32-device-card loader-card" aria-hidden="true">
                      <div className="loader-line short" />
                      <div className="loader-line medium" />
                      <div className="loader-line long" />
                      <div className="loader-line medium" />
                    </div>
                  </>
                )}
                {arduinoDevices.length === 0 && !esp32DiscoveryLoading && (
                  <div className="esp32-device-card">
                    <strong>Aucun ESP32 detecte</strong>
                    <span>Branche un bridge USB ou configure un bridge Wi-Fi.</span>
                  </div>
                )}
                {arduinoDevices.map((device) => {
                  const routedHands = routedHandsByTarget.get(normalizeDeviceTarget(device)) ?? [];
                  return (
                    <div key={device.id} className="esp32-device-card">
                      <div className="esp32-card-top">
                        <strong>{device.label}</strong>
                        <span className="pill neutral">{deviceStatusLabel(device, routedHands)}</span>
                      </div>
                      <span>Port: {device.portPath || 'n/a'}</span>
                      <span>{profileLabel(device.handProfile)}</span>
                      <span>Mains: {handsLabel(device)}</span>
                      <span>
                        Source: {profileSourceLabel(device.handProfileSource)} · Mode: {deviceModeLabel(device)}
                      </span>
                      {routedHands.length > 0 && (
                        <span className="inline-note ok-note">
                          Routage actif: {routedHands.map((hand) => handDisplayLabel(hand)).join(' + ')}
                        </span>
                      )}
                      {typeof device.motorCount === 'number' && device.motorCount > 0 ? (
                        <div className="esp32-motor-chips">
                          {Array.from({ length: device.motorCount }).map((_, idx) => (
                            <span key={`${device.id}-motor-${idx}`} className="step-chip">
                              Moteur {idx + 1}
                            </span>
                          ))}
                        </div>
                      ) : (
                        <div className="inline-note warn-note">Moteurs non identifies</div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>

            {setupIsSimple ? (
              <>
                <div className="step-strip">
                  <div className={`step-chip ${connected ? 'on' : ''}`}>1. Connect</div>
                  <div className={`step-chip ${probeIds.length > 0 ? 'on' : ''}`}>2. Probe IDs</div>
                  <div className={`step-chip ${guidedExpectedCovered ? 'on' : ''}`}>3. Ready</div>
                </div>

                <div className="metric-grid">
                  <div className="metric">
                    <span>Controller detected</span>
                    <strong>{controllerPreferredPort || 'No'}</strong>
                  </div>
                  <div className="metric">
                    <span>Connected port</span>
                    <strong>{appState?.connected_port || 'n/a'}</strong>
                  </div>
                  <div className="metric">
                    <span>Board</span>
                    <strong>{boardType}</strong>
                  </div>
                  <div className="metric">
                    <span>Probe IDs</span>
                    <strong>{probeIds.join(', ') || 'none'}</strong>
                  </div>
                </div>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={setupAutoStartupEnabled}
                    onChange={(e) => setSetupAutoStartupEnabled(e.target.checked)}
                  />
                  Auto-connect + auto-probe when controller serial is detected (ESP32 / USB-UART / Arduino)
                </label>

                <div className="row">
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('setup_auto_connect_probe', async () => {
                        await runSetupAutoConnectAndProbe(false);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.setup_auto_connect_probe)}
                  >
                    Auto Connect + Probe
                  </button>
                  {showExpertFeatures && (
                    <button
                      type="button"
                      className="secondary"
                      onClick={() =>
                        void runTask('setup_refresh_ports', async () => {
                          await refreshPorts();
                          return true;
                        })
                      }
                      disabled={Boolean(busy.setup_refresh_ports)}
                    >
                      Refresh Ports
                    </button>
                  )}
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('setup_disconnect', async () => {
                        await disconnectController();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.setup_disconnect) || !connected}
                  >
                    Disconnect
                  </button>
                </div>

                {showExpertFeatures && (
                  <>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={autoRouteByHand}
                        onChange={(e) => setAutoRouteByHand(e.target.checked)}
                      />
                      Auto-route commands by hand mapping
                    </label>
                    <div className="row">
                      <button
                        type="button"
                        className="secondary"
                        onClick={() =>
                          void runTask('setup_auto_assign_controllers', async () => {
                            await runAutoAssignHandControllers();
                            return true;
                          })
                        }
                        disabled={Boolean(busy.setup_auto_assign_controllers)}
                      >
                        Auto Assign Controllers
                      </button>
                    </div>
                    <div className="inline-note">
                      Hand routing: right={resolvedHandPorts.right || 'n/a'} | left={resolvedHandPorts.left || 'n/a'}
                    </div>
                  </>
                )}
                <div className="inline-note">Auto Connect + Probe IDs: {setupAutoDetectedIdsText || 'none'}</div>

                <div className={`inline-note ${guidedExpectedCovered ? 'ok-note' : ''}`}>
                  {guidedExpectedCovered
                    ? 'Expected IDs are detected. You can move to Calibration/3D Control.'
                    : 'If no IDs are found: check power, wiring, and ESP32 bridge firmware.'}
                </div>
              </>
            ) : (
              <>
                <div className="step-strip">
                  <div className={`step-chip ${guidedStep >= 1 ? 'on' : ''}`}>1. Connect</div>
                  <div className={`step-chip ${guidedStep >= 2 ? 'on' : ''}`}>2. Probe IDs</div>
                  <div className={`step-chip ${guidedStep >= 3 ? 'on' : ''}`}>3. Move</div>
                </div>
                <p>{guidedHint}</p>

            <h3>Step 1: Connect Controller</h3>
            <div className="form-grid">
              <label>
                Port
                <select value={selectedPort} onChange={(e) => setSelectedPort(e.target.value)}>
                  <option value="AUTO">AUTO detect</option>
                  {portsByType.map((port) => (
                    <option key={port.device} value={port.device}>
                      {port.device} ({port.board_type})
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Baudrate
                <input
                  type="number"
                  value={baudrate}
                  onChange={(e) => setBaudrate(Number(e.target.value) || 1_000_000)}
                />
              </label>
              <label>
                Timeout (s)
                <input
                  type="number"
                  step="0.01"
                  value={timeoutSec}
                  onChange={(e) => setTimeoutSec(Number(e.target.value) || 0.1)}
                />
              </label>
            </div>
            <div className="row">
              <button
                type="button"
                onClick={() =>
                  void runTask('auto_connect', async () => {
                    await connectController(true);
                    return true;
                  })
                }
                disabled={Boolean(busy.auto_connect)}
              >
                Auto Connect
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('connect', async () => {
                    await connectController(false);
                    return true;
                  })
                }
                disabled={Boolean(busy.connect)}
              >
                Connect Selected
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('disconnect', async () => {
                    await disconnectController();
                    return true;
                  })
                }
                disabled={Boolean(busy.disconnect) || !connected}
              >
                Disconnect
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('refresh_ports', async () => {
                    await refreshPorts();
                    return true;
                  })
                }
                disabled={Boolean(busy.refresh_ports)}
              >
                Refresh Ports
              </button>
            </div>

            <details className="advanced-block" open={Boolean(preflight && preflight.messages.length > 0)}>
              <summary>Environment Check (startup)</summary>
              <div className="advanced-body">
                <div className="inline-note">
                  Required: {preflight?.required_ok ? 'OK' : 'Missing dependencies'}
                </div>
                {preflight && preflight.messages.length > 0 && (
                  <div className="diag-next">
                    {preflight.messages.map((msg) => (
                      <div key={msg} className="diag-step">
                        {msg}
                      </div>
                    ))}
                  </div>
                )}
                {preflight && preflight.suggestions.length > 0 && (
                  <div className="diag-next">
                    <h4>Suggested Commands</h4>
                    {preflight.suggestions.map((s) => (
                      <div key={s} className="diag-step">
                        {s}
                      </div>
                    ))}
                  </div>
                )}
                <div className="row">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('preflight_check', async () => {
                        await runPreflightCheck();
                        return true;
                      })
                    }
                  >
                    Re-run Environment Check
                  </button>
                </div>
              </div>
            </details>

            <details className="advanced-block" open>
              <summary>ESP32 Firmware (optional)</summary>
              <div className="advanced-body">
                <div className="inline-note">
                  {!flashCheck?.installed
                    ? 'arduino-cli not detected. Install it to flash from GUI.'
                    : !flashCheck.esp32_core_installed
                      ? `arduino-cli detected (${flashCheck.version || 'version n/a'}) but ESP32 core is missing.`
                      : `arduino-cli + ESP32 core detected (${flashCheck.version || 'version n/a'})`}
                </div>
                <div className={`inline-note ${busy.flash_esp32 ? 'warn-note' : ''}`}>
                  {busy.flash_esp32
                    ? `Flashing in progress... do not unplug ESP32. ${flashElapsedSec}s elapsed.`
                    : `Status: ${flashStatus}`}
                </div>
                {busy.flash_esp32 && flashLiveLogs.length > 0 && (
                  <div className="inline-note">
                    Live: {flashLiveLogs[flashLiveLogs.length - 1]}
                  </div>
                )}
                <div className="form-grid">
                  <label>
                    ESP32 Port
                    <input
                      type="text"
                      value={flashPortOverride}
                      onChange={(e) => setFlashPortOverride(e.target.value)}
                      placeholder="/dev/cu.usbmodem1101"
                    />
                  </label>
                  <label>
                    Board FQBN
                    <input
                      type="text"
                      value={flashFqbn}
                      onChange={(e) => setFlashFqbn(e.target.value)}
                      placeholder="esp32:esp32:esp32"
                    />
                  </label>
                  <label>
                    Optional flags
                    <input
                      type="text"
                      value={flashExtraFlags}
                      onChange={(e) => setFlashExtraFlags(e.target.value)}
                      placeholder="-DBRIDGE_BUS_RX_PIN=16 -DBRIDGE_BUS_TX_PIN=17 -DBRIDGE_BUS_BAUD=1000000"
                    />
                  </label>
                  <label>
                    Wi-Fi SSID
                    <input
                      type="text"
                      value={flashWifiSsid}
                      onChange={(e) => setFlashWifiSsid(e.target.value)}
                      placeholder="AmazingHand-Setup"
                    />
                  </label>
                  <label>
                    Wi-Fi Password
                    <input
                      type="password"
                      value={flashWifiPassword}
                      onChange={(e) => setFlashWifiPassword(e.target.value)}
                      placeholder="Wi-Fi password"
                    />
                  </label>
                  <label>
                    TCP Port (Wi-Fi)
                    <input
                      type="number"
                      min={1}
                      max={65535}
                      value={flashWifiTcpPort}
                      onChange={(e) => setFlashWifiTcpPort(Math.max(1, Math.min(65535, Number(e.target.value) || 7777)))}
                    />
                  </label>
                  <label>
                    ESP32 Host/IP (Wi-Fi)
                    <input
                      type="text"
                      value={flashWifiHost}
                      onChange={(e) => setFlashWifiHost(e.target.value)}
                      placeholder="esp32.local ou 192.168.1.50"
                    />
                  </label>
                </div>
                <div className="inline-note">Ces réglages sont sauvegardés: SSID/mot de passe/port sont injectés au flash, et Host/IP est utilisé pour la détection/commande Wi-Fi.</div>
                <div className="row">
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('flash_refresh_check', async () => {
                        await refreshFlashCheck();
                        return true;
                      })
                    }
                    className="secondary"
                  >
                    Check Flash Tool
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('flash_save_wifi', async () => {
                        await saveEsp32FirmwareWifi();
                        return true;
                      })
                    }
                    className="secondary"
                    disabled={Boolean(busy.flash_save_wifi)}
                  >
                    Save Wi-Fi Config
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('flash_esp32', async () => {
                        await runEsp32Flash();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.flash_esp32) || !flashCheck?.installed || !flashCheck.esp32_core_installed}
                  >
                    Flash ESP32 Bridge Firmware
                  </button>
                </div>
                {flashResult && (
                  <>
                    <div className={`inline-note ${flashResult.ok ? 'ok-note' : ''}`}>
                      {flashResult.message}
                    </div>
                    {flashResult.hints && flashResult.hints.length > 0 && (
                      <div className="flash-hints">
                        {flashResult.hints.map((hint, idx) => (
                          <div key={`flash-hint-${idx}`} className="inline-note warn-note">
                            {idx + 1}. {hint}
                          </div>
                        ))}
                      </div>
                    )}
                    <textarea
                      className="log-textarea"
                      readOnly
                      value={
                        `Compile rc=${flashResult.compile.returncode}\n` +
                        `${flashResult.compile.stdout || ''}\n${flashResult.compile.stderr || ''}\n` +
                        (flashResult.upload
                          ? `\nUpload rc=${flashResult.upload.returncode}\n${flashResult.upload.stdout || ''}\n${flashResult.upload.stderr || ''}`
                          : '')
                      }
                    />
                  </>
                )}
                {(busy.flash_esp32 || flashLiveLogs.length > 0) && (
                  <textarea className="log-textarea" readOnly value={flashLiveLogs.join('\n')} />
                )}
              </div>
            </details>

            <h3>Step 2: Detect Motors</h3>
            <div className="form-grid">
              <label>
                Scan Min ID
                <input type="number" value={scanMin} onChange={(e) => setScanMin(Number(e.target.value) || 1)} />
              </label>
              <label>
                Scan Max ID
                <input type="number" value={scanMax} onChange={(e) => setScanMax(Number(e.target.value) || 30)} />
              </label>
              <label>
                Assistant baudrates
                <input
                  type="text"
                  value={diagBaudratesText}
                  onChange={(e) => setDiagBaudratesText(e.target.value)}
                  placeholder="1000000,115200,500000"
                />
              </label>
            </div>
            <div className="row">
              <button
                type="button"
                onClick={() =>
                  void runTask('probe', async () => {
                    await probeBus(false);
                    return true;
                  })
                }
                disabled={Boolean(busy.probe) || !connected}
              >
                Probe Servo Bus
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('bridge_diag', async () => {
                    await runBridgeDiagnosis();
                    return true;
                  })
                }
                disabled={Boolean(busy.bridge_diag)}
              >
                Run Power/Wiring Assistant
              </button>
            </div>
            <div className="inline-note">
              Probe IDs: {probeIds.join(', ') || 'none'}
              {probeMode ? ` | ${probeMode}` : ''}
            </div>
            <div className={`inline-note ${guidedExpectedCovered ? 'ok-note' : ''}`}>
              {guidedExpectedCovered
                ? `Expected IDs for ${guidedIdHand} are already detected. You can skip motor ID setup.`
                : 'Motor ID setup is optional: use it only if IDs are wrong or missing.'}
            </div>

            <details className="advanced-block">
              <summary>Optional: Guided Motor ID Setup (only if needed)</summary>
              <div className="advanced-body">
                <div className="inline-note">Using active hand: {guidedIdHand}</div>

                <div className="row">
                  <button type="button" className="secondary" onClick={() => fillGuidedIdsFromProbe(guidedIdHand)}>
                    Fill From Probe
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      setInfo(`${guidedIdHand}: motor ID setup skipped (already configured)`);
                      pushEvent(`${guidedIdHand}: guided motor ID setup skipped`);
                    }}
                  >
                    Skip (Already OK)
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('guided_auto_map', async () => {
                        await doAutoMapForHand(guidedIdHand);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.guided_auto_map) || !connected}
                  >
                    Auto-map (order)
                  </button>
                  <button type="button" className="secondary" onClick={() => clearGuidedIds(guidedIdHand)}>
                    Clear Inputs
                  </button>
                </div>

                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Motor Slot</th>
                        <th>Target ID</th>
                        <th>Current ID (detected)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {guidedTargetIds.length === 0 && (
                        <tr>
                          <td colSpan={3}>No hand target IDs loaded yet.</td>
                        </tr>
                      )}
                      {guidedTargetIds.map((targetId, idx) => (
                        <tr key={`${guidedIdHand}-${idx}`}>
                          <td>{MOTOR_SLOT_LABELS[idx] ?? `M${idx + 1}`}</td>
                          <td>{targetId}</td>
                          <td>
                            <input
                              type="number"
                              value={guidedSlotValues[idx] ?? ''}
                              onChange={(e) =>
                                setGuidedIdSlots((prev) => {
                                  const next = [...prev[guidedIdHand]];
                                  next[idx] = e.target.value;
                                  return { ...prev, [guidedIdHand]: next };
                                })
                              }
                              placeholder={probeIds[idx] !== undefined ? String(probeIds[idx]) : ''}
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="inline-note">
                  Filled slots: {guidedSlotDetectedCount}/8 | Parsed IDs: {guidedLooseParsedIds.join(', ') || 'none'}
                </div>

                <div className="row">
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('guided_apply_mapping', async () => {
                        await applyGuidedIdMapping(guidedIdHand);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.guided_apply_mapping) || !connected}
                  >
                    Apply Guided ID Mapping
                  </button>
                </div>
              </div>
            </details>

            {bridgeDiagnosis && (
              <div className="diagnosis-panel">
                <div className="diagnosis-summary">{bridgeDiagnosis.summary}</div>
                <div className="inline-note">
                  Port: {bridgeDiagnosis.port} | Board: {bridgeDiagnosis.board_type} | Working baud:{' '}
                  {bridgeDiagnosis.working_baudrate ?? 'none'}
                </div>
                <div className="inline-note">IDs found: {bridgeDiagnosis.detected_ids.join(', ') || 'none'}</div>
              </div>
            )}

            {showExpertFeatures && setupViewMode === 'advanced' && (
              <details className="advanced-block">
                <summary>Multi-Controller Mapping</summary>
                <div className="advanced-body">
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={autoRouteByHand}
                      onChange={(e) => setAutoRouteByHand(e.target.checked)}
                    />
                    Auto-route commands by hand mapping
                  </label>
                  <div className="row">
                    <button
                      type="button"
                      onClick={() =>
                        void runTask('advanced_auto_assign_controllers', async () => {
                          await runAutoAssignHandControllers();
                          return true;
                        })
                      }
                      disabled={Boolean(busy.advanced_auto_assign_controllers)}
                    >
                      Auto Assign Controllers
                    </button>
                  </div>
                  <div className="inline-note">
                    right={resolvedHandPorts.right || 'n/a'} | left={resolvedHandPorts.left || 'n/a'}
                  </div>
                  <textarea className="log-textarea" readOnly value={controllerAssignmentsJson} />
                </div>
              </details>
            )}
              </>
            )}
          </section>

        </main>
      )}

      {mode === 'Calibration' && (
        <main className="grid two">
          <section className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div>
                <h2 style={{ marginBottom: 2 }}>Calibration Moteurs</h2>
                <p style={{ margin: 0 }}>Main : <strong>{setupHand}</strong> · Progression : <strong>{calibDoneCount}/8</strong></p>
              </div>
            </div>

            {showExpertFeatures && (
              <div className="row compact calibration-mode-switch">
                <button
                  type="button"
                  className={calibrationViewMode === 'simple' ? 'active' : 'secondary'}
                  onClick={() => setCalibrationViewMode('simple')}
                >
                  Simple
                </button>
                <button
                  type="button"
                  className={calibrationViewMode === 'advanced' ? 'active' : 'secondary'}
                  onClick={() => setCalibrationViewMode('advanced')}
                >
                  Advanced
                </button>
              </div>
            )}

            {calibrationIsSimple ? (
              <>
                <div className="calibration-toolbar">
                  <div className="inline-note">Active hand from Setup: {setupHand}</div>
                  <div className="row compact">
                    <button
                      type="button"
                      className={calibFlowMode === 'new' ? 'active' : 'secondary'}
                      onClick={() => setCalibFlowMode('new')}
                    >
                      New Motor
                    </button>
                    <button
                      type="button"
                      className={calibFlowMode === 'recalibrate' ? 'active' : 'secondary'}
                      onClick={() => setCalibFlowMode('recalibrate')}
                    >
                      Recalibrate
                    </button>
                    <button type="button" className="secondary" onClick={() => resetCalibrationProgress(setupHand)}>
                      Reset Progress
                    </button>
                  </div>
                </div>

                <div className="metric-grid">
                  <div className="metric">
                    <span>Current slot</span>
                    <strong>{calibSlot + 1}</strong>
                  </div>
                  <div className="metric">
                    <span>Slot label</span>
                    <strong>{calibSlotLabel}</strong>
                  </div>
                  <div className="metric">
                    <span>Target ID</span>
                    <strong>{selectedSlotTargetId || 'n/a'}</strong>
                  </div>
                  <div className="metric">
                    <span>Detected ID</span>
                    <strong>{calibDetectedId ?? 'none'}</strong>
                  </div>
                  <div className="metric">
                    <span>Middle (live)</span>
                    <strong>{calibMotorDeg !== null ? `${calibMotorDeg.toFixed(2)}°` : 'n/a'}</strong>
                  </div>
                  <div className="metric">
                    <span>Progress</span>
                    <strong>{calibDoneCount}/8 done</strong>
                  </div>
                </div>

                <div className="calibration-slot-grid">
                  {MOTOR_SLOT_SHORT_LABELS.map((shortLabel, idx) => {
                    const target = Number(selectedHandData?.ids?.[idx] ?? 0);
                    const done = Boolean(calibProgressSlots[idx]);
                    const active = idx === calibSlot;
                    return (
                      <button
                        key={`simple-calib-slot-chip-${shortLabel}`}
                        type="button"
                        className={`calibration-slot-chip ${active ? 'active' : ''} ${done ? 'done' : ''}`}
                        onClick={() => selectCalibrationSlot(idx)}
                      >
                        <strong>{shortLabel}</strong>
                        <span>ID {target || '-'}</span>
                        <em>{done ? 'Done' : 'Todo'}</em>
                      </button>
                    );
                  })}
                </div>

                <div className="row compact calibration-nav">
                  <button type="button" className="secondary" onClick={() => moveCalibrationSlot(-1)}>
                    Previous Slot
                  </button>
                  <button type="button" className="secondary" onClick={() => moveCalibrationSlot(1)}>
                    Next Slot
                  </button>
                  <button type="button" className="secondary" onClick={() => markCalibrationSlotDone(setupHand, calibSlot, false)}>
                    Mark Todo
                  </button>
                  <button type="button" className="secondary" onClick={() => markCalibrationSlotDone(setupHand, calibSlot, true)}>
                    Mark Done
                  </button>
                </div>

                <div className="row">
                  <button
                    type="button"
                    onClick={() => {
                      setSimpleAutoChainEnabled((prev) => {
                        if (prev) {
                          setSimpleAutoAwaitingUnplug(false);
                          setSimpleAutoLastSeenId(null);
                          setSimpleAutoRuntimeMessage('Auto-chain paused.');
                          setSimpleAutoLastProbeIds([]);
                        } else {
                          setSimpleAutoRuntimeMessage('Auto-chain started. Waiting for exactly one motor.');
                        }
                        return !prev;
                      });
                    }}
                    disabled={!connected}
                  >
                    {simpleAutoChainEnabled ? 'Stop Auto Chain' : 'Start Auto Chain'}
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_simple_step', async () => {
                        await runSimpleAutoStep();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_simple_step) || !connected}
                  >
                    Run One Auto Step Now
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_simple_save_now', async () => {
                        await saveHand(setupHand);
                        await loadHand(setupHand);
                        setSimpleAutoRuntimeMessage(`${setupHand}: configuration saved manually.`);
                        setInfo(`${setupHand}: hand config saved`);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_simple_save_now)}
                  >
                    Save Hand Config Now
                  </button>
                  <button type="button" className="secondary" onClick={() => stopSimpleAutoChain()}>
                    Reset Auto State
                  </button>
                </div>

                <div className="step-strip">
                  <div className={`step-chip ${connected ? 'on' : ''}`}>1. Connect</div>
                  <div className={`step-chip ${calibDetectedId ? 'on' : ''}`}>2. Detect</div>
                  <div className={`step-chip ${!calibNeedsIdAssign ? 'on' : ''}`}>3. ID</div>
                  <div className={`step-chip ${calibIsCurrentDone ? 'on' : ''}`}>4. Save</div>
                </div>

                <div className={`inline-note ${simpleAutoAwaitingUnplug ? 'warn-note' : 'ok-note'}`}>{simpleAutoStatus}</div>
                <div className="inline-note">Auto probe IDs: {simpleAutoLastProbeIds.join(', ') || 'none'}</div>
                <div className="inline-note">
                  Workflow: plug one motor, wait auto step, unplug it, plug next motor. The slot advances automatically.
                </div>
              </>
            ) : (
              <>
                <div className="calibration-toolbar">
              <div className="inline-note">Active hand from Setup: {setupHand}</div>
              <div className="row compact">
                <button
                  type="button"
                  className={calibFlowMode === 'new' ? 'active' : 'secondary'}
                  onClick={() => setCalibFlowMode('new')}
                >
                  New Motor (ID + middle)
                </button>
                <button
                  type="button"
                  className={calibFlowMode === 'recalibrate' ? 'active' : 'secondary'}
                  onClick={() => setCalibFlowMode('recalibrate')}
                >
                  Recalibrate Only
                </button>
                <button type="button" className="secondary" onClick={() => resetCalibrationProgress(setupHand)}>
                  Reset Progress
                </button>
              </div>
            </div>

            <div className="metric-grid">
              <div className="metric">
                <span>Slot</span>
                <strong>{calibSlot + 1}</strong>
              </div>
              <div className="metric">
                <span>Slot label</span>
                <strong>{calibSlotLabel}</strong>
              </div>
              <div className="metric">
                <span>Target ID</span>
                <strong>{selectedSlotTargetId || 'n/a'}</strong>
              </div>
              <div className="metric">
                <span>Detected ID</span>
                <strong>{calibDetectedId ?? 'none'}</strong>
              </div>
              <div className="metric">
                <span>Live position</span>
                <strong>{calibMotorDeg !== null ? `${calibMotorDeg.toFixed(2)}°` : 'n/a'}</strong>
              </div>
              <div className="metric">
                <span>Progress</span>
                <strong>{calibDoneCount}/8 done</strong>
              </div>
            </div>

            <div className="calibration-slot-grid">
              {MOTOR_SLOT_SHORT_LABELS.map((shortLabel, idx) => {
                const target = Number(selectedHandData?.ids?.[idx] ?? 0);
                const done = Boolean(calibProgressSlots[idx]);
                const active = idx === calibSlot;
                return (
                  <button
                    key={`calib-slot-chip-${shortLabel}`}
                    type="button"
                    className={`calibration-slot-chip ${active ? 'active' : ''} ${done ? 'done' : ''}`}
                    onClick={() => selectCalibrationSlot(idx)}
                  >
                    <strong>{shortLabel}</strong>
                    <span>ID {target || '-'}</span>
                    <em>{done ? 'Done' : 'Todo'}</em>
                  </button>
                );
              })}
            </div>

            <div className="row compact calibration-nav">
              <button type="button" className="secondary" onClick={() => moveCalibrationSlot(-1)}>
                Previous Slot
              </button>
              <button type="button" className="secondary" onClick={() => moveCalibrationSlot(1)}>
                Next Slot
              </button>
              <button type="button" className="secondary" onClick={() => markCalibrationSlotDone(setupHand, calibSlot, false)}>
                Mark Slot Todo
              </button>
              <button type="button" className="secondary" onClick={() => markCalibrationSlotDone(setupHand, calibSlot, true)}>
                Mark Slot Done
              </button>
            </div>

            <div className="step-strip">
              <div className={`step-chip ${connected ? 'on' : ''}`}>1. Connect</div>
              <div className={`step-chip ${calibDetectedId ? 'on' : ''}`}>2. Detect One ID</div>
              <div className={`step-chip ${!calibNeedsIdAssign ? 'on' : ''}`}>3. ID Mapping</div>
              <div className={`step-chip ${calibIsCurrentDone ? 'on' : ''}`}>4. Capture + Save</div>
            </div>

            <div className="calibration-step-grid">
              <article className="calibration-step-card">
                <h3>Step 1: Detect single motor</h3>
                <p>Keep only one motor on the bus for this step.</p>
                <div className="row">
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('calib_detect_one', async () => {
                        await probeSingleCalibrationMotor();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_detect_one) || !connected}
                  >
                    Detect One Motor
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_read_pos', async () => {
                        await refreshCalibrationMotorPos();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_read_pos) || !connected || calibrationMotorId <= 0}
                  >
                    Read Position
                  </button>
                </div>
              </article>

              <article className="calibration-step-card">
                <h3>Step 2: ID for selected slot</h3>
                <p>
                  {calibFlowMode === 'new'
                    ? 'For new motors: assign detected ID to slot target ID.'
                    : 'Recalibrate mode: skip ID rewrite unless ID is wrong.'}
                </p>
                <div className="row">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_assign_id', async () => {
                        await assignCalibrationIdToSlot();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_assign_id) || !connected || calibDetectedId === null || calibFlowMode !== 'new'}
                  >
                    Assign ID To Slot
                  </button>
                </div>
              </article>

              <article className="calibration-step-card">
                <h3>Step 3: Mechanical center adjustment</h3>
                <div className="form-grid">
                  <label>
                    Nudge step (deg)
                    <input
                      type="number"
                      min={1}
                      max={30}
                      value={calibNudgeDeg}
                      onChange={(e) => setCalibNudgeDeg(Math.max(1, Math.min(30, Number(e.target.value) || 10)))}
                    />
                  </label>
                  <label>
                    Slot middle target (deg)
                    <input
                      type="number"
                      value={selectedSlotMiddle}
                      onChange={(e) => updateDraftMiddleAtSlot(setupHand, calibSlot, Number(e.target.value) || 0)}
                    />
                  </label>
                </div>
                <div className="row">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_nudge_minus', async () => {
                        await nudgeCalibrationMotor(-Math.abs(calibNudgeDeg));
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_nudge_minus) || !connected || calibrationMotorId <= 0}
                  >
                    Nudge -{Math.abs(calibNudgeDeg)}°
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_nudge_plus', async () => {
                        await nudgeCalibrationMotor(Math.abs(calibNudgeDeg));
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_nudge_plus) || !connected || calibrationMotorId <= 0}
                  >
                    Nudge +{Math.abs(calibNudgeDeg)}°
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_go_middle', async () => {
                        await moveCalibrationMotorAbs(selectedSlotMiddle);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_go_middle) || !connected || calibrationMotorId <= 0}
                  >
                    Go To Slot Middle
                  </button>
                </div>
                <div className="row">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_torque_on_motor', async () => {
                        await setCalibrationMotorTorque(1);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_torque_on_motor) || !connected || calibrationMotorId <= 0}
                  >
                    Torque ON
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_torque_free_motor', async () => {
                        await setCalibrationMotorTorque(3);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_torque_free_motor) || !connected || calibrationMotorId <= 0}
                  >
                    Torque FREE
                  </button>
                  <button
                    type="button"
                    className="danger"
                    onClick={() =>
                      void runTask('calib_torque_off_motor', async () => {
                        await setCalibrationMotorTorque(0);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_torque_off_motor) || !connected || calibrationMotorId <= 0}
                  >
                    Torque OFF
                  </button>
                </div>
              </article>

              <article className="calibration-step-card">
                <h3>Step 4: Capture and save</h3>
                <p>Capture middle from live position, then save and continue to next slot.</p>
                <div className="row">
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('calib_capture_middle_slot', async () => {
                        await captureCalibrationMiddle();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_capture_middle_slot) || !connected || calibrationMotorId <= 0}
                  >
                    Capture Middle For Slot
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() =>
                      void runTask('calib_save_hand', async () => {
                        await saveHand(setupHand);
                        await loadHand(setupHand);
                        markCalibrationSlotDone(setupHand, calibSlot, true);
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_save_hand)}
                  >
                    Save Hand Config
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      void runTask('calib_save_next', async () => {
                        await saveCalibrationAndNext();
                        return true;
                      })
                    }
                    disabled={Boolean(busy.calib_save_next)}
                  >
                    Save + Next Slot
                  </button>
                </div>
              </article>
            </div>

            <div className={`inline-note ${calibNeedsIdAssign ? 'warn-note' : 'ok-note'}`}>
              {calibNeedsIdAssign
                ? 'Detected ID differs from target ID. Run "Assign ID To Slot" before final save.'
                : 'ID mapping is aligned for this slot. Continue with center capture and save.'}
            </div>
            <div className="inline-note">
              Current slot: {calibSlotLabel}. Recommended process: detect, assign ID if needed, nudge, capture, then save.
            </div>
              </>
            )}
          </section>

          {!calibrationIsSimple ? (
            <section className="card">
            <h2 style={{ marginBottom: 2 }}>Calibration Manuelle</h2>
            <p>Édition directe des IDs, positions milieu et profil de sécurité.</p>
            <label>
              Servo IDs ({setupHand})
              <textarea
                value={handDraft[setupHand].idsText}
                onChange={(e) =>
                  setHandDraft((prev) => ({
                    ...prev,
                    [setupHand]: { ...prev[setupHand], idsText: e.target.value },
                  }))
                }
              />
            </label>
            <label>
              Middle positions deg ({setupHand})
              <textarea
                value={handDraft[setupHand].middleText}
                onChange={(e) =>
                  setHandDraft((prev) => ({
                    ...prev,
                    [setupHand]: { ...prev[setupHand], middleText: e.target.value },
                  }))
                }
              />
            </label>
            <div className="row">
              <button
                type="button"
                onClick={() =>
                  void runTask('manual_save_hand', async () => {
                    await saveHand(setupHand);
                    return true;
                  })
                }
                disabled={Boolean(busy.manual_save_hand)}
              >
                Save Hand Config
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('manual_capture_middle', async () => {
                    await captureMiddle(setupHand);
                    return true;
                  })
                }
                disabled={Boolean(busy.manual_capture_middle) || !connected}
              >
                Capture Middle (all 8)
              </button>
            </div>
            <div className="row">
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('manual_torque_on', async () => {
                    await setTorque(setupHand, 1);
                    return true;
                  })
                }
                disabled={Boolean(busy.manual_torque_on) || !connected}
              >
                Torque On
              </button>
              <button
                type="button"
                className="danger"
                onClick={() =>
                  void runTask('manual_torque_off', async () => {
                    await setTorque(setupHand, 0);
                    return true;
                  })
                }
                disabled={Boolean(busy.manual_torque_off) || !connected}
              >
                Torque Off
              </button>
            </div>
            <div className="row">
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('manual_reset_zero_free', async () => {
                    await resetDetectedMotorsToZeroAndFree();
                    return true;
                  })
                }
                disabled={Boolean(busy.manual_reset_zero_free) || !connected}
              >
                Reset Detected Motors to 0° + Torque FREE
              </button>
            </div>
            <div className="inline-note">
              Action helper: probe bus, move each detected ID to 0°, then set torque free so you can place horns manually.
            </div>
            <div className="row">
              <button
                type="button"
                className="secondary"
                onClick={() => prepareFineTuneSecondStep()}
              >
                Step 2: Start Fine-Tune (slot by slot)
              </button>
            </div>
            <div className="inline-note">
              Opens simple calibration in recalibrate mode so you can fine-tune each slot without rewriting IDs.
            </div>

            <h3>Quick ID Utility</h3>
            <div className="form-grid">
              <label>
                Old ID
                <input type="number" value={oldId} onChange={(e) => setOldId(Number(e.target.value) || 1)} />
              </label>
              <label>
                New ID
                <input type="number" value={newId} onChange={(e) => setNewId(Number(e.target.value) || 1)} />
              </label>
            </div>
            <div className="row">
              <button
                type="button"
                onClick={() =>
                  void runTask('manual_change_id', async () => {
                    await doChangeId();
                    return true;
                  })
                }
                disabled={Boolean(busy.manual_change_id) || !connected}
              >
                Change ID
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('manual_auto_map', async () => {
                    await doAutoMap();
                    return true;
                  })
                }
                disabled={Boolean(busy.manual_auto_map) || !connected}
              >
                Auto-map from Probe
              </button>
            </div>
            <div className="inline-note">Current IDs: {selectedHandData?.ids?.join(', ') || 'n/a'}</div>
            <div className="inline-note">
              Middle: {selectedHandData?.middle_pos_deg?.map((x) => x.toFixed(1)).join(', ') || 'n/a'}
            </div>

            <details className="advanced-block" open>
              <summary>Safety Profile</summary>
              <div className="advanced-body">
                <div className="form-grid">
                  <label>
                    Max speed
                    <input
                      type="text"
                      inputMode="numeric"
                      value={safetyDraft.max_speed}
                      onChange={(e) => {
                        setSafetyDraftDirty(true);
                        setSafetyDraft((prev) => ({ ...prev, max_speed: e.target.value }));
                      }}
                    />
                  </label>
                  <label>
                    Close angle (deg)
                    <input
                      type="text"
                      inputMode="decimal"
                      value={safetyDraft.close_angle_deg}
                      onChange={(e) => {
                        setSafetyDraftDirty(true);
                        setSafetyDraft((prev) => ({ ...prev, close_angle_deg: e.target.value }));
                      }}
                    />
                  </label>
                  <label>
                    Open angle (deg)
                    <input
                      type="text"
                      inputMode="decimal"
                      value={safetyDraft.open_angle_deg}
                      onChange={(e) => {
                        setSafetyDraftDirty(true);
                        setSafetyDraft((prev) => ({ ...prev, open_angle_deg: e.target.value }));
                      }}
                    />
                  </label>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    void runTask('manual_save_safety', async () => {
                      await saveSafety();
                      return true;
                    })
                  }
                  disabled={Boolean(busy.manual_save_safety)}
                >
                  Save Safety
                </button>
              </div>
            </details>
            </section>
          ) : (
            <section className="card">
              <h2 style={{ marginBottom: 2 }}>Assistant Auto-Calibration</h2>
              <p>Branche un moteur, attend le scan automatique, passe au suivant.</p>
              <div className="step-strip">
                <div className={`step-chip ${connected ? 'on' : ''}`}>Controller</div>
                <div className={`step-chip ${simpleAutoChainEnabled ? 'on' : ''}`}>Auto Chain</div>
                <div className={`step-chip ${simpleAutoAwaitingUnplug ? 'on' : ''}`}>Swap Motor</div>
                <div className={`step-chip ${calibIsCurrentDone ? 'on' : ''}`}>Slot Saved</div>
              </div>
              <div className="inline-note">
                Hand: {setupHand} | Slot: {calibSlot + 1} ({calibSlotLabel}) | Target ID: {selectedSlotTargetId || 'n/a'}
              </div>
              <div className="inline-note">Detected IDs: {probeIds.join(', ') || 'none'}</div>
              <div className={`inline-note ${calibNeedsIdAssign ? 'warn-note' : 'ok-note'}`}>
                {calibNeedsIdAssign
                  ? 'New mode: ID remap needed for current slot.'
                  : 'ID mapping OK or skipped (recalibrate mode).'}
              </div>
              <div className="row">
                <button
                  type="button"
                  onClick={() =>
                    void runTask('simple_force_probe', async () => {
                      await probeBus(false);
                      return true;
                    })
                  }
                  disabled={Boolean(busy.simple_force_probe) || !connected}
                >
                  Refresh Probe
                </button>
                <button
                  type="button"
                  className="secondary"
                  onClick={() =>
                    void runTask('simple_capture_middle_current', async () => {
                      await captureCalibrationMiddle();
                      await saveHand(setupHand);
                      return true;
                    })
                  }
                  disabled={Boolean(busy.simple_capture_middle_current) || !connected || calibrationMotorId <= 0}
                >
                  Manual Override: Capture+Save
                </button>
              </div>
            </section>
          )}
        </main>
      )}

      {mode === '3D Control' && (
        <main className={`three-control-layout ${threeFullscreen ? 'fullscreen' : ''}`}>
          <section
            className="card three-control-stage"
            ref={(el) => {
              threeStageRef.current = el;
            }}
          >
            <div className="three-page-header">
              <div className="three-page-title">
                <h2>
                  {shouldRenderBothHands ? 'Mains 3D (gauche + droite)' : `Main 3D (${threeDisplayHands[0]})`}
                </h2>
                <span className="inline-note" style={{ fontSize: '0.7rem' }}>
                  {shouldRenderBothHands
                    ? `gauche (${resolvedHandPorts.left || 'n/a'}) + droite (${resolvedHandPorts.right || 'n/a'})`
                    : `${threeHand} — ${resolvedHandPorts[threeHand] || appState?.connected_port || 'n/a'} — ${profileLabel(aggregateHandProfile)}`}
                </span>
              </div>
              <div className="three-page-actions">
                <button
                  type="button"
                  className="secondary"
                  onClick={() =>
                    void runTask('three_probe', async () => {
                      await probeBus(false);
                      return true;
                    })
                  }
                  disabled={Boolean(busy.three_probe) || !connected}
                >
                  Refresh IDs
                </button>
                {showExpertFeatures && (
                  <button type="button" className="secondary" onClick={() => void toggleThreeFullscreen()}>
                    {threeFullscreen ? 'Exit FS' : 'Fullscreen'}
                  </button>
                )}
              </div>
            </div>

            <div className={`three-stage-canvas ${shouldRenderBothHands ? 'multi-hand' : ''}`}>
              {threeDisplayHands.map((renderHand) => {
                const routedTarget = String(resolvedHandPorts[renderHand] || '').trim();
                const routeOnline = routedTarget ? connectedTargetSet.has(routedTarget) : false;
                const renderMotorRows = buildLiveMotorRows(
                  hands[renderHand],
                  probeIds,
                  motorDegrees[renderHand] ?? {}
                );
                return (
                  <div key={`three-canvas-${renderHand}`} className="three-canvas-slot">
                    <div className="three-canvas-slot-head">
                      <span className="inline-note">{handDisplayLabel(renderHand)}</span>
                      <span className={`inline-note ${routedTarget ? (routeOnline ? 'ok-note' : 'warn-note') : ''}`}>
                        ESP32: {routedTarget || 'n/a'}
                      </span>
                      <div className="three-hand-quick-actions">
                        <button type="button" className="secondary" onClick={() => void runTask(`three_open_${renderHand}`, async () => { await runCloseAllBatch([renderHand], openCommandDeg, 'open'); setInfo(`${renderHand}: open all`); pushEvent(`${renderHand}: open all`); return true; })} disabled={Boolean(busy[`three_open_${renderHand}`]) || (!connected && !bridgeActionReady)}>Open</button>
                        <button type="button" className="secondary" onClick={() => void runTask(`three_close_${renderHand}`, async () => { await runCloseAllBatch([renderHand], closeCommandDeg, 'close'); setInfo(`${renderHand}: close all`); pushEvent(`${renderHand}: close all`); return true; })} disabled={Boolean(busy[`three_close_${renderHand}`]) || (!connected && !bridgeActionReady)}>Close</button>
                        <button type="button" onClick={() => void runTask(`three_middle_${renderHand}`, async () => { await applyMiddlePoseBatch([renderHand]); setInfo(`${renderHand}: middle`); pushEvent(`${renderHand}: middle`); return true; })} disabled={Boolean(busy[`three_middle_${renderHand}`]) || !connected}>Mid</button>
                        <button type="button" className="danger" onClick={() => void runTask(`three_torque_off_${renderHand}`, async () => { await setTorque(renderHand, 0); return true; })} disabled={Boolean(busy[`three_torque_off_${renderHand}`]) || !connected}>Off</button>
                      </div>
                    </div>
                    <HandThreeView
                      hand={renderHand}
                      handConfig={hands[renderHand]}
                      fingerStates={fingerStates[renderHand]}
                      detectedIds={probeIds}
                      motorDegrees={motorDegrees[renderHand] ?? {}}
                      openCommandDeg={openCommandDeg}
                      closeCommandDeg={closeCommandDeg}
                      selectedMotorSlot={activeHand === renderHand ? selectedMotorSlot : null}
                      className="immersive"
                      showLegend={false}
                      onMotorClick={(slot, motorId) => {
                        setActiveHandManual(renderHand);
                        selectMotor(renderHand, slot, motorId);
                      }}
                      onFingerClick={(fingerIndex) =>
                        void runTask(`three_toggle_finger_${renderHand}_${fingerIndex}`, async () => {
                          setActiveHandManual(renderHand);
                          await toggleFingerMotion(renderHand, fingerIndex);
                          return true;
                        })
                      }
                    />
                  </div>
                );
              })}
            </div>

            <div className="three-quick-actions">
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('three_open', async () => {
                    await runCloseAllBatch(threeActionHands, openCommandDeg, 'open');
                    const targetLabel = threeActionHands.join(' + ');
                    setInfo(`${targetLabel}: open all -> ${openCommandDeg.toFixed(0)}° from middle`);
                    pushEvent(`${targetLabel}: open all -> ${openCommandDeg.toFixed(0)}° from middle (motor directions applied)`);
                    return true;
                  })
                }
                disabled={Boolean(busy.three_open) || (!connected && !bridgeActionReady)}
              >
                Open All
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('three_close', async () => {
                    await runCloseAllBatch(threeActionHands, closeCommandDeg, 'close');
                    const targetLabel = threeActionHands.join(' + ');
                    setInfo(`${targetLabel}: close all -> ${closeCommandDeg.toFixed(0)}° from middle`);
                    pushEvent(`${targetLabel}: close all -> ${closeCommandDeg.toFixed(0)}° from middle (motor directions applied)`);
                    return true;
                  })
                }
                disabled={Boolean(busy.three_close) || (!connected && !bridgeActionReady)}
              >
                Close All
              </button>
              <button
                type="button"
                onClick={() =>
                  void runTask('three_middle', async () => {
                    const targetHands = await applyMiddlePoseBatch(threeActionHands);
                    const targetLabel = targetHands.join(' + ');
                    setInfo(`${targetLabel}: middle pose`);
                    pushEvent(`${targetLabel}: middle pose`);
                    return true;
                  })
                }
                disabled={Boolean(busy.three_middle) || !connected}
                >
                  Middle All
                </button>
              {showExpertFeatures && (
                <button
                  type="button"
                  onClick={() =>
                    void runTask('three_sweep', async () => {
                      for (const hand of threeActionHands) {
                        await runThreeSweepTest(hand);
                      }
                      return true;
                    })
                  }
                  disabled={Boolean(busy.three_sweep) || !connected}
                >
                  Sweep Test
                </button>
              )}
              <button
                type="button"
                className="danger"
                onClick={() =>
                  void runTask('three_torque_off', async () => {
                    for (const hand of threeActionHands) {
                      await setTorque(hand, 0);
                    }
                    return true;
                  })
                }
                disabled={Boolean(busy.three_torque_off) || !connected}
                >
                  Torque Off
                </button>
            </div>

            {shouldRenderBothHands ? (
              <MediaPipeDualTeleop
                connected={connected}
                speed={Math.max(1, Math.floor(safety.max_speed))}
                openCommandDeg={openCommandDeg}
                closeCommandDeg={closeCommandDeg}
                onSendHandVectorBatch={(hand, vectors, speedVal) => sendHandVectorBatch(hand, vectors, speedVal)}
                onSendHandMotorTargets={(hand, targets, speedVal) => sendHandMotorTargets(hand, targets, speedVal)}
                onSendDualHandVectorBatch={(canUseDualControllerBatch || splitRoutingActive)
                  ? (leftVectors, rightVectors, speedVal) => sendDualHandVectorBatch(leftVectors, rightVectors, speedVal)
                  : undefined}
                onEvent={(message) => pushEvent(message)}
                onError={(message) => setError(message)}
              />
            ) : (
              <MediaPipeTeleop
                hand={mediaPipeSingleHand}
                connected={connected}
                speed={Math.max(1, Math.floor(safety.max_speed))}
                openCommandDeg={openCommandDeg}
                closeCommandDeg={closeCommandDeg}
                onSendHandVectorBatch={(vectors, speedVal) => sendHandVectorBatch(mediaPipeSingleHand, vectors, speedVal)}
                onSendHandMotorTargets={(targets, speedVal) => sendHandMotorTargets(mediaPipeSingleHand, targets, speedVal)}
                onSendFingerVector={(fingerIndex, closeDeg, sideDeg, speedVal) =>
                  sendFingerVector(mediaPipeSingleHand, fingerIndex, closeDeg, sideDeg, speedVal)
                }
                onSuggestHand={(nextHand, detectedCameraHand) => {
                  if (nextHand !== activeHand) {
                    pushEvent(
                      `MediaPipe suggestion: detected ${detectedCameraHand} suggests robot ${nextHand}, but active hand follows detected IDs`
                    );
                  }
                }}
                onEvent={(message) => pushEvent(message)}
                onError={(message) => setError(message)}
              />
            )}

            {showExpertFeatures && <div className="motor-debug-panel">
              <div className="motor-debug-toolbar">
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={motorTelemetryEnabled}
                    onChange={(e) => setMotorTelemetryEnabled(e.target.checked)}
                  />
                  Live motor telemetry
                </label>
                <label>
                  Telemetry interval (ms)
                  <input
                    type="number"
                    min={200}
                    value={motorTelemetryIntervalMs}
                    onChange={(e) => setMotorTelemetryIntervalMs(Number(e.target.value) || 350)}
                  />
                </label>
                <button
                  type="button"
                  className="secondary"
                  onClick={() =>
                    void runTask('three_motor_refresh', async () => {
                      for (const hand of threeActionHands) {
                        await fetchHandPositions(hand, true);
                      }
                      return true;
                    })
                  }
                  disabled={Boolean(busy.three_motor_refresh) || !connected}
                >
                  Refresh Motors
                </button>
              </div>

              <div className="motor-control-mode">
                <button
                  type="button"
                  className={threeMotorControlMode === 'pair' ? 'active' : 'secondary'}
                  onClick={() => setThreeMotorControlMode('pair')}
                >
                  Couples (2x2)
                </button>
                <button
                  type="button"
                  className={threeMotorControlMode === 'individual' ? 'active' : 'secondary'}
                  onClick={() => setThreeMotorControlMode('individual')}
                >
                  Individuel (8 moteurs)
                </button>
              </div>

              {threeMotorControlMode === 'pair' ? (
                <div className="pair-slider-grid">
                  {threePairRows.map((row) => (
                    <div key={`pair-slider-${row.idx}`} className="pair-slider-row">
                      <div className="pair-slider-head">
                        <strong>{row.label}</strong>
                        <span>IDs: {row.ids[0]}, {row.ids[1]}</span>
                        <span>
                          Targets hw: {row.targetA.toFixed(1)}° / {row.targetB.toFixed(1)}°
                        </span>
                        <span>
                          Commands: {row.cmdA.toFixed(1)}° / {row.cmdB.toFixed(1)}°
                        </span>
                      </div>
                      <div className="pair-slider-control">
                        <label>Close</label>
                        <input
                          type="range"
                          min={-MOTOR_DEG_LIMIT}
                          max={MOTOR_DEG_LIMIT}
                          step={1}
                          value={row.close}
                          onChange={(e) => onPairCloseSliderChange(threeHand, row.idx, Number(e.target.value) || 0)}
                          disabled={
                            !connected || !Number.isFinite(row.ids[0]) || !Number.isFinite(row.ids[1]) || row.ids[0] <= 0 || row.ids[1] <= 0
                          }
                        />
                        <span>{row.close.toFixed(0)}°</span>
                      </div>
                      <div className="pair-slider-control">
                        <label>Side</label>
                        <input
                          type="range"
                          min={-120}
                          max={120}
                          step={1}
                          value={row.side}
                          onChange={(e) => onPairSideSliderChange(threeHand, row.idx, Number(e.target.value) || 0)}
                          disabled={
                            !connected || !Number.isFinite(row.ids[0]) || !Number.isFinite(row.ids[1]) || row.ids[0] <= 0 || row.ids[1] <= 0
                          }
                        />
                        <span>{row.side.toFixed(0)}°</span>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="motor-slider-grid">
                  {threeMotorRows.map((row) => {
                    const liveDeg = row.deg ?? 0;
                    return (
                      <div
                        key={`motor-slider-${row.slot}`}
                        className={`motor-slider-row ${selectedMotorSlot === row.slot ? 'selected' : ''}`}
                        onClick={() => selectMotor(threeHand, row.slot, row.id)}
                      >
                        <div className="motor-slider-head">
                          <strong>{row.label}</strong>
                          <span>
                            ID: {row.id || 'n/a'} | {row.detected ? 'detected' : 'not detected'} | live: {row.deg !== null ? `${row.deg.toFixed(1)}°` : 'n/a'}{row.hwDeg !== null ? ` | hw: ${row.hwDeg.toFixed(1)}°` : ''}
                          </span>
                        </div>
                        <div className="motor-slider-control">
                          <input
                            type="range"
                            min={-MOTOR_HARDWARE_LIMIT_DEG}
                            max={MOTOR_HARDWARE_LIMIT_DEG}
                            step={1}
                            value={liveDeg}
                            onChange={(e) => onIndividualSliderChange(threeHand, row.slot, Number(e.target.value) || 0)}
                            disabled={!connected || !Number.isFinite(row.id) || row.id <= 0}
                          />
                          <span>{liveDeg.toFixed(1)}°</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
              <div className="inline-note">
                Couples mode: `close` envoie toujours les 2 moteurs en opposition (`m1=+close`, `m2=-close`), puis `side` ajoute un decalage lateral avec signe/gain dependants du doigt et de la main, avant application de `motor_direction`.
              </div>
              <div className="inline-note">
                Presets Open/Close utilisent les offsets sécurité autour du middle calibré: open={openCommandDeg.toFixed(0)}°, middle=0°, close={closeCommandDeg.toFixed(0)}°.
              </div>
            </div>}

            <div className="three-finger-grid">
              {threeFingerRows.map((row) => (
                <div
                  key={`three-finger-${row.idx}`}
                  className={`three-finger-row ${row.detected ? 'detected' : 'missing'} ${row.state}`}
                >
                  <div className="three-finger-head">
                    <strong>{row.label}</strong>
                    <span>{row.pair.join(', ') || 'n/a'}</span>
                    <span className={`three-finger-state-badge ${row.state}`}>
                      {row.state}
                    </span>
                  </div>
                  <div className="three-finger-actions">
                    {(['open', 'middle', 'close'] as FingerState[]).map((target) => {
                      const key = `three_finger_${row.idx}_${target}`;
                      return (
                        <button
                          key={key}
                          type="button"
                          className={row.state === target ? 'active' : 'secondary'}
                          onClick={() =>
                            void runTask(key, async () => {
                              await runFingerMotion(threeHand, row.idx, target);
                              return true;
                            })
                          }
                          disabled={Boolean(busy[key]) || !connected}
                        >
                          {target === 'open' ? 'Open' : target === 'close' ? 'Close' : 'Mid'}
                        </button>
                      );
                    })}
                    {showExpertFeatures && (<>
                      <button
                        type="button"
                        className="secondary"
                        onClick={() =>
                          void runTask(`three_finger_${row.idx}_side_left`, async () => {
                            applyFingerSidePreset(threeHand, row.idx, -SIDE_PRESET_DEG);
                            return true;
                          })
                        }
                        disabled={Boolean(busy[`three_finger_${row.idx}_side_left`]) || !connected}
                      >
                        L
                      </button>
                      <button
                        type="button"
                        className="secondary"
                        onClick={() =>
                          void runTask(`three_finger_${row.idx}_side_center`, async () => {
                            applyFingerSidePreset(threeHand, row.idx, 0);
                            return true;
                          })
                        }
                        disabled={Boolean(busy[`three_finger_${row.idx}_side_center`]) || !connected}
                      >
                        C
                      </button>
                      <button
                        type="button"
                        className="secondary"
                        onClick={() =>
                          void runTask(`three_finger_${row.idx}_side_right`, async () => {
                            applyFingerSidePreset(threeHand, row.idx, SIDE_PRESET_DEG);
                            return true;
                          })
                        }
                        disabled={Boolean(busy[`three_finger_${row.idx}_side_right`]) || !connected}
                      >
                        R
                      </button>
                    </>)}
                  </div>
                </div>
              ))}
            </div>

            {showExpertFeatures && (
              <div className="inline-note">
                Astuce: `Open/Middle/Close` gère flexion, `Left/Center/Right` gère déplacement latéral du doigt.
              </div>
            )}
            <div className="inline-note">Current IDs ({threeHand}): {selectedThreeHandData.ids.join(', ') || 'n/a'}</div>
            <div className="inline-note">Detected IDs: {probeIds.join(', ') || 'none'}</div>
          </section>
        </main>
      )}

      {mode === 'Entrainement IA mouvement main' && (
        <main className="grid">
          <section className="card">
            <h2 style={{ marginBottom: 2 }}>Entrainement IA</h2>
            <p>Collecte de poses MediaPipe pour un mapping intelligent vers les commandes moteur.</p>
            <AIHandTrainingPanel
              defaultHand={activeHand}
              connected={connected}
              onResolvePoseTargets={(hand, outputs) => resolvePoseTrainingTargets(hand, outputs)}
              onPreviewPose={(hand, outputs) => previewTrainingPoseOnRealHand(hand, outputs)}
              onEvent={(message) => pushEvent(message)}
              onError={(message) => setError(message)}
            />
          </section>
        </main>
      )}

      {mode === 'IA Piano' && (
        <main className="grid">
          <section className="card">
            <h2 style={{ marginBottom: 2 }}>IA Piano</h2>
            <p>Mode simple sans camera pour tester une sequence de frappe piano sur index, middle et ring.</p>
            <AIPianoPanel
              connected={connected}
              speed={Math.max(1, Math.floor(safety.max_speed))}
              onResolvePoseTargets={(hand, outputs) => resolvePoseTrainingTargets(hand, outputs)}
              onSendHandMotorTargets={(hand, targets, speedVal) => sendHandMotorTargets(hand, targets, speedVal)}
              onFetchHandPositions={(hand, noisy) => fetchHandPositions(hand, noisy)}
              onEvent={(message) => pushEvent(message)}
              onError={(message) => setError(message)}
            />
          </section>
        </main>
      )}

      {mode === 'Diagnostics' && (
        <main className="grid two">
          <section className="card">
            <h2 style={{ marginBottom: 2 }}>Monitoring Temps Réel</h2>
            <p>Vue d'ensemble du système et diagnostic.</p>
            <div className="metric-grid">
              <div className="metric">
                <span>Connected</span>
                <strong>{connected ? 'Yes' : 'No'}</strong>
              </div>
              <div className="metric">
                <span>Port</span>
                <strong>{appState?.connected_port || 'n/a'}</strong>
              </div>
              <div className="metric">
                <span>Board</span>
                <strong>{boardType}</strong>
              </div>
              <div className="metric">
                <span>Last IDs</span>
                <strong>{probeIds.join(', ') || 'none'}</strong>
              </div>
            </div>
            <div className="row">
              <button
                type="button"
                onClick={() =>
                  void runTask('monitor_refresh', async () => {
                    await refreshState();
                    await refreshPorts();
                    return true;
                  })
                }
                disabled={Boolean(busy.monitor_refresh)}
              >
                Refresh Now
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('monitor_probe', async () => {
                    await probeBus(false);
                    return true;
                  })
                }
                disabled={Boolean(busy.monitor_probe) || !connected}
              >
                Probe Now
              </button>
            </div>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={monitorEnabled}
                onChange={(e) => setMonitorEnabled(e.target.checked)}
              />
              Auto-refresh state
            </label>
            <label>
              Auto-refresh interval (ms)
              <input
                type="number"
                min={400}
                value={monitorIntervalMs}
                onChange={(e) => setMonitorIntervalMs(Number(e.target.value) || 1200)}
              />
            </label>
            <h3>Event Log</h3>
            <div className="event-log">
              {events.length === 0 && <div className="muted">No event yet.</div>}
              {events.map((line) => (
                <div key={line}>{line}</div>
              ))}
            </div>
          </section>

          <section className="card">
            <h2 style={{ marginBottom: 2 }}>Rapports & Audit</h2>
            <p>Diagnostics matériels et rapports sauvegardés.</p>
            <div className="row">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={auditHands.right}
                  onChange={(e) => setAuditHands((prev) => ({ ...prev, right: e.target.checked }))}
                />
                Right
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={auditHands.left}
                  onChange={(e) => setAuditHands((prev) => ({ ...prev, left: e.target.checked }))}
                />
                Left
              </label>
              <label>
                Scan passes
                <input
                  type="number"
                  value={auditScans}
                  onChange={(e) => setAuditScans(Number(e.target.value) || 3)}
                />
              </label>
            </div>
            <div className="row">
              <button
                type="button"
                onClick={() =>
                  void runTask('run_audit', async () => {
                    await runHardwareAudit();
                    return true;
                  })
                }
                disabled={Boolean(busy.run_audit) || !connected}
              >
                Run Hardware Audit
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() =>
                  void runTask('load_reports', async () => {
                    await loadReports();
                    return true;
                  })
                }
                disabled={Boolean(busy.load_reports)}
              >
                Refresh Reports
              </button>
            </div>
            <div className="inline-note">Report path: {auditReportPath || 'n/a'}</div>
            <textarea readOnly value={auditReportText} className="log-textarea tall" />
            <div className="report-list">
              {reports.length === 0 && <div className="muted">No report file yet.</div>}
              {reports.map((report) => (
                <button
                  key={report.name}
                  type="button"
                  className="report-item"
                  onClick={() =>
                    void runTask('open_report', async () => {
                      await loadReportByName(report.name);
                      return true;
                    })
                  }
                >
                  <span>{report.name}</span>
                  <span>{new Date(report.mtime * 1000).toLocaleString()}</span>
                </button>
              ))}
            </div>

            {bridgeDiagnosis && (
              <details className="advanced-block">
                <summary>Last Power/Wiring Assistant Report</summary>
                <div className="advanced-body">
                  <div className="diag-check-grid">
                    {bridgeDiagnosis.checklist.map((item) => (
                      <div key={item.key} className={`diag-check ${item.status}`}>
                        <strong>{item.key}</strong>
                        <span>{item.status.toUpperCase()}</span>
                        <p>{item.detail}</p>
                      </div>
                    ))}
                  </div>
                  <div className="diag-next">
                    <h4>Next Actions</h4>
                    {bridgeDiagnosis.next_actions.map((step) => (
                      <div key={step} className="diag-step">
                        {step}
                      </div>
                    ))}
                  </div>
                </div>
              </details>
            )}
          </section>
        </main>
      )}
      </div>
    </div>
  );
}
