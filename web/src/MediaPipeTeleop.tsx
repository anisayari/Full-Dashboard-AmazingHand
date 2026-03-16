import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiGet, apiPost, type HandName } from './api';
import { extractPoseFeatures } from './handPoseModel';
import { computeFingerMetrics, computePalmFrame, type FingerMetrics, type MappingLandmark } from './mediapipeMapping';
import MotorInferenceTracePanel, { type MotorInferenceTrace } from './MotorInferenceTracePanel';

interface MediaPipeTeleopProps {
  hand: HandName;
  connected: boolean;
  speed: number;
  openCommandDeg: number;
  closeCommandDeg: number;
  onSendHandVectorBatch?: (vectors: FingerCommand[], speed: number) => Promise<void>;
  onSendHandMotorTargets?: (targetsDeg: number[], speed: number) => Promise<void>;
  onSendFingerVector: (fingerIndex: number, closeDeg: number, sideDeg: number, speed: number) => Promise<void>;
  onSuggestHand?: (nextHand: HandName, detectedCameraHand: 'left' | 'right') => void;
  onEvent?: (message: string) => void;
  onError?: (message: string) => void;
}

interface Landmark {
  x: number;
  y: number;
  z?: number;
}

interface MediaPipeResults {
  multiHandLandmarks?: Landmark[][];
  multiHandedness?: unknown[];
}

interface MediaPipeHands {
  setOptions: (options: Record<string, unknown>) => void;
  onResults: (callback: (results: MediaPipeResults) => void) => void;
  send: (input: { image: HTMLVideoElement }) => Promise<void>;
  close?: () => Promise<void> | void;
}

type MediaPipeHandsCtor = new (config: { locateFile: (file: string) => string }) => MediaPipeHands;

declare global {
  interface Window {
    Hands?: MediaPipeHandsCtor;
  }
}

type Vec3 = { x: number; y: number; z: number };

type FingerConfig = {
  id: number;
  label: string;
  mcp: number;
  pip: number;
  tip: number;
};

const FINGERS: FingerConfig[] = [
  { id: 0, label: 'Index', mcp: 5, pip: 6, tip: 8 },
  { id: 1, label: 'Middle', mcp: 9, pip: 10, tip: 12 },
  { id: 2, label: 'Ring', mcp: 13, pip: 14, tip: 16 },
  { id: 3, label: 'Thumb', mcp: 2, pip: 3, tip: 4 },
];

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [5, 9],
  [9, 13],
  [13, 17],
];

const HANDS_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js';
const TRACE_REFRESH_INTERVAL_MS = 160;

const scriptCache = new Map<string, Promise<void>>();

function loadScript(url: string): Promise<void> {
  const cached = scriptCache.get(url);
  if (cached) {
    return cached;
  }

  const existing = document.querySelector<HTMLScriptElement>(`script[data-ext-url="${url}"]`);
  if (existing) {
    const done = Promise.resolve();
    scriptCache.set(url, done);
    return done;
  }

  const promise = new Promise<void>((resolve, reject) => {
    const script = document.createElement('script');
    script.src = url;
    script.async = true;
    script.defer = true;
    script.dataset.extUrl = url;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error(`Cannot load ${url}`));
    document.head.appendChild(script);
  });

  scriptCache.set(url, promise);
  return promise;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function clampSpeed(value: number): number {
  return Math.max(1, Math.min(200, Math.round(Number(value) || 1)));
}

function vec(p: Landmark): Vec3 {
  return { x: p.x, y: p.y, z: p.z ?? 0 };
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function norm(v: Vec3): number {
  return Math.sqrt(dot(v, v));
}

function dist(a: Landmark, b: Landmark): number {
  const dx = (a.x ?? 0) - (b.x ?? 0);
  const dy = (a.y ?? 0) - (b.y ?? 0);
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function maxPalmAnchorMotion(current: Landmark[] | null, previous: Landmark[] | null): number {
  if (!current || !previous || current.length < 21 || previous.length < 21) {
    return 0;
  }
  const anchorIds = [0, 5, 9, 17] as const;
  let maxValue = 0;
  for (const idx of anchorIds) {
    const cur = current[idx];
    const prev = previous[idx];
    if (!cur || !prev) {
      continue;
    }
    maxValue = Math.max(maxValue, dist(cur, prev));
  }
  return maxValue;
}

function normalize(v: Vec3): Vec3 {
  const n = norm(v);
  if (n < 1e-8) {
    return { x: 0, y: 0, z: 0 };
  }
  return { x: v.x / n, y: v.y / n, z: v.z / n };
}

function extractLabel(results: MediaPipeResults): string {
  const handed = results.multiHandedness;
  if (!Array.isArray(handed) || handed.length === 0) {
    return 'unknown';
  }

  const first = handed[0] as unknown;
  if (Array.isArray(first)) {
    const maybe = first[0] as { label?: string } | undefined;
    return maybe?.label || 'unknown';
  }

  const obj = first as { label?: string; classification?: Array<{ label?: string }> } | null;
  if (obj && typeof obj === 'object') {
    if (obj.label) {
      return obj.label;
    }
    return obj.classification?.[0]?.label || 'unknown';
  }
  return 'unknown';
}

function normalizeHandednessLabel(raw: string): 'left' | 'right' | 'unknown' {
  const label = String(raw || '').trim().toLowerCase();
  if (label.startsWith('left')) {
    return 'left';
  }
  if (label.startsWith('right')) {
    return 'right';
  }
  return 'unknown';
}

function mediaPipeLabelToUserHand(raw: 'left' | 'right' | 'unknown'): 'left' | 'right' | 'unknown' {
  // We send the raw webcam frame to MediaPipe and only mirror the preview.
  // MediaPipe handedness is defined for selfie-style mirrored input, so swap it
  // here to recover the user's actual hand.
  if (raw === 'left') {
    return 'right';
  }
  if (raw === 'right') {
    return 'left';
  }
  return 'unknown';
}

function expectedUserHandForRobotHand(hand: HandName): 'left' | 'right' {
  return hand;
}

interface FingerCommand {
  close: number;
  side: number;
}

interface FingerCommandHistory {
  close: number[];
  side: number[];
}

interface MotorModelListPayload {
  ok: boolean;
  models: Array<{
    session_id?: string;
    hand?: HandName;
    created_at?: string;
    sample_count?: number;
    model_name?: string;
    model_label?: string;
    selected?: boolean;
    validation_mae?: number | null;
    test_mae?: number | null;
  }>;
}

interface MotorModelOption {
  hand: HandName | '';
  sessionId: string;
  modelName: string;
  modelLabel: string;
  createdAt: string;
  sampleCount: number;
  selected: boolean;
  validationMae: number | null;
  testMae: number | null;
}

interface MotorModelSessionGroup {
  sessionId: string;
  hand: HandName | '';
  createdAt: string;
  sampleCount: number;
  selected: boolean;
  bestValidationMae: number | null;
  bestTestMae: number | null;
  bestModelName: string;
  models: Array<MotorModelOption & { rank: number }>;
  isBestSession: boolean;
}

interface MotorModelLoadResponse {
  ok: boolean;
  hand: HandName;
  source_hand: HandName;
  cross_hand_remap: boolean;
  feature_space_remap: boolean;
  session_id: string;
  model_name: string;
  model_label: string;
  artifact_path: string;
  resolved_artifact_path: string;
  cache_hit: boolean;
  model_kind: string;
  feature_count: number;
}

interface LoadedMotorModelState {
  hand: HandName;
  sourceHand: HandName;
  crossHandRemap: boolean;
  featureSpaceRemap: boolean;
  sessionId: string;
  modelName: string;
  modelLabel: string;
  artifactPath: string;
  resolvedArtifactPath: string;
  cacheHit: boolean;
  modelKind: string;
  featureCount: number;
  loadedAtMs: number;
}

type CalibrationPoseKey = 'open_spread' | 'open_relaxed' | 'fist' | 'thumb_fold';

interface CalibrationPoseStep {
  key: CalibrationPoseKey;
  title: string;
  hint: string;
}

interface CalibrationSampleSeries {
  close: number[];
  side: number[];
}

interface FingerCalibrationProfile {
  closeOpen: number;
  closeClosed: number;
  sideCenter: number;
  sideMin: number;
  sideMax: number;
}

function emptyCommands(): FingerCommand[] {
  return [
    { close: 0, side: 0 },
    { close: 0, side: 0 },
    { close: 0, side: 0 },
    { close: 0, side: 0 },
  ];
}

function emptyHistory(): FingerCommandHistory[] {
  return [
    { close: [], side: [] },
    { close: [], side: [] },
    { close: [], side: [] },
    { close: [], side: [] },
  ];
}

function makeCalibrationSeries(): CalibrationSampleSeries[] {
  return [
    { close: [], side: [] },
    { close: [], side: [] },
    { close: [], side: [] },
    { close: [], side: [] },
  ];
}

function makeCalibrationStore(): Record<CalibrationPoseKey, CalibrationSampleSeries[]> {
  return {
    open_spread: makeCalibrationSeries(),
    open_relaxed: makeCalibrationSeries(),
    fist: makeCalibrationSeries(),
    thumb_fold: makeCalibrationSeries(),
  };
}

function summarizeCalibration(accs: CalibrationSampleSeries[]): Array<{ close: number; side: number }> {
  return accs.map((acc) => ({
    close: median(acc.close),
    side: median(acc.side),
  }));
}

function calibrationSampleCount(accs: CalibrationSampleSeries[]): number {
  return accs[0]?.close.length ?? 0;
}

function mapCloseMetric(metric: number, profile: FingerCalibrationProfile): number {
  const span = Math.max(0.08, profile.closeClosed - profile.closeOpen);
  return clamp((metric - profile.closeOpen) / span, 0, 1);
}

function mapSideMetric(metric: number, profile: FingerCalibrationProfile): number {
  if (metric >= profile.sideCenter) {
    const positiveSpan = Math.max(0.08, profile.sideMax - profile.sideCenter);
    return clamp((metric - profile.sideCenter) / positiveSpan, 0, 1);
  }
  const negativeSpan = Math.max(0.08, profile.sideCenter - profile.sideMin);
  return clamp((metric - profile.sideCenter) / negativeSpan, -1, 0);
}

function buildCloseProfile(openMetric: number, closedMetric: number, minSpan: number): { closeOpen: number; closeClosed: number } {
  const lo = Math.min(openMetric, closedMetric);
  const hi = Math.max(openMetric, closedMetric);
  let closeOpen = clamp(lo - 0.03, 0, 1);
  let closeClosed = clamp(hi + 0.04, 0, 1);
  if (closeClosed - closeOpen < minSpan) {
    const center = (closeOpen + closeClosed) * 0.5;
    closeOpen = clamp(center - minSpan * 0.5, 0, 1);
    closeClosed = clamp(center + minSpan * 0.5, 0, 1);
  }
  return { closeOpen, closeClosed };
}

function pushWindow(values: number[], value: number, size = 5): void {
  values.push(value);
  while (values.length > size) {
    values.shift();
  }
}

function median(values: number[]): number {
  if (values.length === 0) {
    return 0;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) {
    return (sorted[mid - 1] + sorted[mid]) * 0.5;
  }
  return sorted[mid];
}

function updateAdaptiveRange(range: { min: number; max: number }, value: number, margin = 0.03): void {
  if (!Number.isFinite(range.min) || !Number.isFinite(range.max)) {
    range.min = value - margin;
    range.max = value + margin;
    return;
  }

  if (value < range.min) {
    range.min = value;
  }

  if (value > range.max) {
    range.max = value;
  }
}

const FILTER_WINDOW = 5;
const MOTION_FRAMES_REQUIRED = 3;
const LARGE_MOVE_BYPASS_DEG = 16;
const MAX_STEP_PER_FRAME_DEG = 11;
const CLOSE_SNAP_DEG = 6;
const CALIBRATION_SAMPLES = 28;
const WRIST_ONLY_PALM_MOTION_THRESHOLD = 0.02;
const CALIBRATION_MAX_PALM_MOTION = 0.01;
const CALIBRATION_MAX_INTRINSIC_MOTION = 0.018;
const CALIBRATION_MIN_CLOSE_SPAN = [0.18, 0.18, 0.18, 0.16];
const CALIBRATION_DEFAULT_SIDE_SPAN = [0.34, 0.2, 0.34, 0.5];
const CALIBRATION_STEPS: CalibrationPoseStep[] = [
  {
    key: 'open_spread',
    title: 'Main ouverte, doigts ecartes',
    hint: 'Tiens la main face camera, doigts bien ouverts et ecartes.',
  },
  {
    key: 'open_relaxed',
    title: 'Main ouverte, doigts detendus',
    hint: 'Garde la main ouverte, doigts a plat et naturellement rapproches.',
  },
  {
    key: 'fist',
    title: 'Poing ferme',
    hint: 'Ferme tous les doigts au maximum.',
  },
  {
    key: 'thumb_fold',
    title: 'Pouce replie vers la paume',
    hint: 'Garde la main ouverte et replie seulement le pouce sous ou vers l index.',
  },
];

function normalizeMotorModelOptions(raw: MotorModelListPayload | null | undefined, hand: HandName): MotorModelOption[] {
  if (!raw || !Array.isArray(raw.models)) {
    return [];
  }
  return raw.models
    .filter(Boolean)
    .map((model) => {
      const modelHand: HandName | '' = model.hand === 'left' || model.hand === 'right' ? model.hand : '';
      return {
        hand: modelHand,
      sessionId: String(model.session_id || ''),
      modelName: String(model.model_name || ''),
      modelLabel: String(model.model_label || model.model_name || 'Modele'),
      createdAt: String(model.created_at || ''),
      sampleCount: Number(model.sample_count ?? 0),
      selected: Boolean(model.selected),
        validationMae: Number.isFinite(Number(model.validation_mae)) ? Number(model.validation_mae) : null,
        testMae: Number.isFinite(Number(model.test_mae)) ? Number(model.test_mae) : null,
      };
    })
    .sort((a, b) => {
      const selectedDiff = Number(b.selected) - Number(a.selected);
      if (selectedDiff !== 0) {
        return selectedDiff;
      }
      return b.createdAt.localeCompare(a.createdAt);
    });
}

function metricSortValue(value: number | null | undefined): number {
  return Number.isFinite(Number(value)) ? Number(value) : Number.POSITIVE_INFINITY;
}

function compareModelOptions(a: MotorModelOption, b: MotorModelOption, hand: HandName): number {
  const valDiff = metricSortValue(a.validationMae) - metricSortValue(b.validationMae);
  if (Math.abs(valDiff) > 1e-9) {
    return valDiff;
  }
  const testDiff = metricSortValue(a.testMae) - metricSortValue(b.testMae);
  if (Math.abs(testDiff) > 1e-9) {
    return testDiff;
  }
  const sameHandDiff = Number(b.hand === hand) - Number(a.hand === hand);
  if (sameHandDiff !== 0) {
    return sameHandDiff;
  }
  const selectedDiff = Number(b.selected) - Number(a.selected);
  if (selectedDiff !== 0) {
    return selectedDiff;
  }
  return a.modelLabel.localeCompare(b.modelLabel);
}

function buildMotorModelSessionGroups(options: MotorModelOption[], hand: HandName): MotorModelSessionGroup[] {
  const grouped = new Map<string, MotorModelSessionGroup>();
  options.forEach((option) => {
    const existing = grouped.get(option.sessionId);
    if (existing) {
      existing.models.push({ ...option, rank: 0 });
      if (option.selected) {
        existing.selected = true;
      }
      if (!existing.createdAt && option.createdAt) {
        existing.createdAt = option.createdAt;
      }
      if (!existing.sampleCount && option.sampleCount) {
        existing.sampleCount = option.sampleCount;
      }
      if (!existing.hand && option.hand) {
        existing.hand = option.hand;
      }
      return;
    }
    grouped.set(option.sessionId, {
      sessionId: option.sessionId,
      hand: option.hand,
      createdAt: option.createdAt,
      sampleCount: option.sampleCount,
      selected: option.selected,
      bestValidationMae: null,
      bestTestMae: null,
      bestModelName: '',
      models: [{ ...option, rank: 0 }],
      isBestSession: false,
    });
  });

  const sessions = Array.from(grouped.values()).map((session) => {
    const sortedModels = [...session.models].sort((a, b) => compareModelOptions(a, b, hand));
    const rankedModels = sortedModels.map((model, index) => ({ ...model, rank: index + 1 }));
    const bestModel = rankedModels[0];
    return {
      ...session,
      models: rankedModels,
      bestValidationMae: Number.isFinite(Number(bestModel?.validationMae)) ? Number(bestModel.validationMae) : null,
      bestTestMae: Number.isFinite(Number(bestModel?.testMae)) ? Number(bestModel.testMae) : null,
      bestModelName: bestModel?.modelName || '',
    };
  });

  const bestSession = [...sessions].sort((a, b) => {
    const valDiff = metricSortValue(a.bestValidationMae) - metricSortValue(b.bestValidationMae);
    if (Math.abs(valDiff) > 1e-9) {
      return valDiff;
    }
    const testDiff = metricSortValue(a.bestTestMae) - metricSortValue(b.bestTestMae);
    if (Math.abs(testDiff) > 1e-9) {
      return testDiff;
    }
    return b.createdAt.localeCompare(a.createdAt);
  })[0];

  return sessions
    .map((session) => ({
      ...session,
      isBestSession: Boolean(bestSession && session.sessionId === bestSession.sessionId),
    }))
    .sort((a, b) => {
      const bestDiff = Number(b.isBestSession) - Number(a.isBestSession);
      if (bestDiff !== 0) {
        return bestDiff;
      }
      const sameHandDiff = Number(b.hand === hand) - Number(a.hand === hand);
      if (sameHandDiff !== 0) {
        return sameHandDiff;
      }
      const selectedDiff = Number(b.selected) - Number(a.selected);
      if (selectedDiff !== 0) {
        return selectedDiff;
      }
      const valDiff = metricSortValue(a.bestValidationMae) - metricSortValue(b.bestValidationMae);
      if (Math.abs(valDiff) > 1e-9) {
        return valDiff;
      }
      return b.createdAt.localeCompare(a.createdAt);
    });
}

export default function MediaPipeTeleop({
  hand,
  connected,
  speed,
  openCommandDeg,
  closeCommandDeg,
  onSendHandVectorBatch,
  onSendHandMotorTargets,
  onSendFingerVector,
  onSuggestHand,
  onEvent,
  onError,
}: MediaPipeTeleopProps): JSX.Element {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const handsRef = useRef<MediaPipeHands | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const pendingFrameRef = useRef<boolean>(false);
  const runningRef = useRef<boolean>(false);
  const sendingRef = useRef<boolean>(false);
  const pendingSendRef = useRef<boolean>(false);
  const queuedCommandsRef = useRef<FingerCommand[]>(emptyCommands());
  const lastSentMsRef = useRef<number>(0);
  const lastSentRef = useRef<FingerCommand[]>(emptyCommands());
  const smoothRef = useRef<FingerCommand[]>(emptyCommands());
  const historyRef = useRef<FingerCommandHistory[]>(emptyHistory());
  const motionFramesRef = useRef<number[]>([0, 0, 0, 0]);
  const sideBaselineRef = useRef<Array<{ sum: number; count: number }>>([
    { sum: 0, count: 0 },
    { sum: 0, count: 0 },
    { sum: 0, count: 0 },
    { sum: 0, count: 0 },
  ]);
  const closeRangeRef = useRef<Array<{ min: number; max: number }>>([
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
  ]);
  const prevFingerMetricsRef = useRef<Array<{ close: number; side: number } | null>>([null, null, null, null]);
  const sideRangeRef = useRef<Array<{ min: number; max: number }>>([
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
  ]);
  const prevLandmarksRef = useRef<Landmark[] | null>(null);
  const lastUiUpdateMsRef = useRef<number>(0);
  const calibrationStoreRef = useRef<Record<CalibrationPoseKey, CalibrationSampleSeries[]>>(makeCalibrationStore());
  const calibrationProfileRef = useRef<FingerCalibrationProfile[] | null>(null);
  const calibrationCollectingRef = useRef<boolean>(false);
  const calibrationStepRef = useRef<number>(0);
  const calibrationModeRef = useRef<boolean>(false);
  const mismatchRef = useRef<boolean>(false);
  const lastHintRef = useRef<string>('');
  const lastHintAtRef = useRef<number>(0);
  const lastSuggestedHandRef = useRef<HandName | null>(null);
  const lastSuggestAtRef = useRef<number>(0);
  const inferencePendingRef = useRef<boolean>(false);
  const motorTargetsPendingRef = useRef<boolean>(false);
  const motorTargetsSendingRef = useRef<boolean>(false);
  const queuedMotorTargetsRef = useRef<number[]>([]);
  const lastInferenceMsRef = useRef<number>(0);
  const lastTraceRequestMsRef = useRef<number>(0);
  const drawPreviewRef = useRef<(landmarks: Landmark[] | null) => void>(() => {});
  const processLandmarksRef = useRef<(landmarks: Landmark[] | null, detectedLabel: string) => void>(() => {});

  const [running, setRunning] = useState<boolean>(false);
  const [driveEnabled, setDriveEnabled] = useState<boolean>(true);
  const [controlMode, setControlMode] = useState<'direct' | 'inference'>('direct');
  const [mirror, setMirror] = useState<boolean>(true);
  const [sendIntervalMs, setSendIntervalMs] = useState<number>(55);
  const [sideMaxDeg, setSideMaxDeg] = useState<number>(120);
  const [sideGain, setSideGain] = useState<number>(2.0);
  const [smoothing, setSmoothing] = useState<number>(0.28);
  const [closeDeadbandDeg, setCloseDeadbandDeg] = useState<number>(2.6);
  const [sideDeadbandDeg, setSideDeadbandDeg] = useState<number>(3.8);
  const [sendDeadbandDeg, setSendDeadbandDeg] = useState<number>(2.4);
  const [motionThreshold, setMotionThreshold] = useState<number>(0.012);
  const [teleopSpeed, setTeleopSpeed] = useState<number>(() => clampSpeed(speed));
  const [traceEnabled, setTraceEnabled] = useState<boolean>(false);
  const [status, setStatus] = useState<string>('Idle');
  const [handedness, setHandedness] = useState<string>('unknown');
  const [handHint, setHandHint] = useState<string>('');
  const [liveCommands, setLiveCommands] = useState<FingerCommand[]>(emptyCommands());
  const [calibrationMode, setCalibrationMode] = useState<boolean>(false);
  const [calibrationStep, setCalibrationStep] = useState<number>(0);
  const [calibrationCollecting, setCalibrationCollecting] = useState<boolean>(false);
  const [calibrationProgress, setCalibrationProgress] = useState<number>(0);
  const [calibrationStatus, setCalibrationStatus] = useState<string>('No guided calibration yet.');
  const [calibrationReady, setCalibrationReady] = useState<boolean>(false);
  const [modelOptions, setModelOptions] = useState<MotorModelOption[]>([]);
  const [modelsStatus, setModelsStatus] = useState<string>('Chargement des modeles IA...');
  const [selectedSessionId, setSelectedSessionId] = useState<string>('');
  const [selectedModelName, setSelectedModelName] = useState<string>('');
  const [predictedTargets, setPredictedTargets] = useState<number[]>([]);
  const [activeModelState, setActiveModelState] = useState<LoadedMotorModelState | null>(null);
  const [modelLoadPending, setModelLoadPending] = useState<boolean>(false);
  const [modelLoadMessage, setModelLoadMessage] = useState<string>('');
  const [modelTrace, setModelTrace] = useState<MotorInferenceTrace | null>(null);

  const controlModeRef = useRef<'direct' | 'inference'>('direct');
  const selectedSessionIdRef = useRef<string>('');
  const selectedModelNameRef = useRef<string>('');
  const preloadSeqRef = useRef<number>(0);
  const pendingTraceDebugKeyRef = useRef<string>('');
  const activeModelStateRef = useRef<LoadedMotorModelState | null>(null);
  const traceEnabledRef = useRef<boolean>(false);

  const settingsRef = useRef({
    driveEnabled,
    sendIntervalMs,
    openCommandDeg,
    closeCommandDeg,
    sideMaxDeg,
    sideGain,
    smoothing,
    closeDeadbandDeg,
    sideDeadbandDeg,
    sendDeadbandDeg,
    motionThreshold,
    speed: teleopSpeed,
  });

  useEffect(() => {
    settingsRef.current = {
      driveEnabled,
      sendIntervalMs,
      openCommandDeg,
      closeCommandDeg,
      sideMaxDeg,
      sideGain,
      smoothing,
      closeDeadbandDeg,
      sideDeadbandDeg,
      sendDeadbandDeg,
      motionThreshold,
      speed: teleopSpeed,
    };
  }, [
    driveEnabled,
    sendIntervalMs,
    openCommandDeg,
    closeCommandDeg,
    sideMaxDeg,
    sideGain,
    smoothing,
    closeDeadbandDeg,
    sideDeadbandDeg,
    sendDeadbandDeg,
    motionThreshold,
    teleopSpeed,
  ]);

  useEffect(() => {
    setTeleopSpeed(clampSpeed(speed));
  }, [speed]);

  useEffect(() => {
    controlModeRef.current = controlMode;
  }, [controlMode]);

  useEffect(() => {
    if (traceEnabled) {
      lastTraceRequestMsRef.current = 0;
    } else {
      lastTraceRequestMsRef.current = 0;
      setModelTrace(null);
    }
    traceEnabledRef.current = traceEnabled;
  }, [traceEnabled]);

  useEffect(() => {
    activeModelStateRef.current = activeModelState;
  }, [activeModelState]);

  const logMotorDebug = useCallback((event: string, payload?: Record<string, unknown>, level = 'INFO') => {
    void apiPost('/api/debug/frontend-log', {
      level,
      event,
      payload: {
        hand,
        ...(payload ?? {}),
        ts: Date.now(),
      },
    }).catch(() => {
      // Never block teleop on debug log transport errors.
    });
  }, [hand]);

  useEffect(() => {
    calibrationStepRef.current = calibrationStep;
  }, [calibrationStep]);

  useEffect(() => {
    calibrationModeRef.current = calibrationMode;
  }, [calibrationMode]);

  useEffect(() => {
    selectedSessionIdRef.current = selectedSessionId;
    selectedModelNameRef.current = selectedModelName;
  }, [selectedModelName, selectedSessionId]);

  useEffect(() => {
    lastInferenceMsRef.current = 0;
    lastTraceRequestMsRef.current = 0;
  }, [controlMode, selectedSessionId, selectedModelName, traceEnabled]);

  useEffect(() => {
    pendingSendRef.current = false;
    queuedCommandsRef.current = emptyCommands();
    lastSentRef.current = emptyCommands();
    motorTargetsPendingRef.current = false;
    motorTargetsSendingRef.current = false;
    queuedMotorTargetsRef.current = [];
    if (controlMode === 'inference') {
      setStatus((current) => (
        current.startsWith('Inference error:')
          ? current
          : 'Inference IA active. Aucun mapping direct ne sera envoye.'
      ));
    } else {
      setModelTrace(null);
    }
  }, [controlMode]);

  const loadMotorModels = useCallback(async () => {
    const response = await apiGet<MotorModelListPayload>('/api/ml/motor-models');
    const nextOptions = normalizeMotorModelOptions(response, hand);
    setModelOptions(nextOptions);
    if (nextOptions.length === 0) {
      setModelsStatus('Aucun modele IA sauvegarde.');
      setSelectedSessionId('');
      setSelectedModelName('');
      setActiveModelState(null);
      setModelTrace(null);
      setModelLoadMessage('');
      return;
    }
    setModelsStatus('Modeles IA charges. Priorite a la meme main, remap cross-hand autorise.');
    const currentSessionId = selectedSessionIdRef.current;
    const currentModelName = selectedModelNameRef.current;
    const currentExists = nextOptions.some(
      (option) => option.sessionId === currentSessionId && option.modelName === currentModelName
    );
    if (!currentExists) {
      const preferred = nextOptions.find((option) => option.hand === hand && option.selected)
        ?? nextOptions.find((option) => option.hand === hand)
        ?? nextOptions.find((option) => option.selected)
        ?? nextOptions[0];
      setSelectedSessionId(preferred.sessionId);
      setSelectedModelName(preferred.modelName);
    }
  }, [hand]);

  const selectedModelOption = useMemo(
    () => modelOptions.find((option) => option.sessionId === selectedSessionId && option.modelName === selectedModelName) ?? null,
    [modelOptions, selectedModelName, selectedSessionId]
  );

  const preloadSelectedModel = useCallback(async (sessionId: string, modelName: string) => {
    const requestSeq = preloadSeqRef.current + 1;
    const selectionKey = `${hand}:${sessionId}:${modelName}`;
    preloadSeqRef.current = requestSeq;
    setModelLoadPending(true);
    setModelLoadMessage('Chargement du modele actif...');
    logMotorDebug('motor_model_selection_requested', {
      session_id: sessionId,
      model_name: modelName,
    });
    try {
      const response = await apiPost<MotorModelLoadResponse>('/api/ml/motor-models/load', {
        hand,
        session_id: sessionId,
        model_name: modelName,
      });
      if (requestSeq !== preloadSeqRef.current) {
        return;
      }
      setActiveModelState({
        hand: response.hand,
        sourceHand: response.source_hand,
        crossHandRemap: Boolean(response.cross_hand_remap),
        featureSpaceRemap: Boolean(response.feature_space_remap),
        sessionId: response.session_id,
        modelName: response.model_name,
        modelLabel: response.model_label,
        artifactPath: response.artifact_path,
        resolvedArtifactPath: response.resolved_artifact_path,
        cacheHit: Boolean(response.cache_hit),
        modelKind: response.model_kind,
        featureCount: Number(response.feature_count || 0),
        loadedAtMs: Date.now(),
      });
      setModelLoadPending(false);
      setModelLoadMessage('');
      pendingTraceDebugKeyRef.current = selectionKey;
      logMotorDebug('motor_model_selection_loaded', {
        session_id: response.session_id,
        model_name: response.model_name,
        source_hand: response.source_hand,
        target_hand: response.hand,
        cross_hand_remap: response.cross_hand_remap,
        feature_space_remap: response.feature_space_remap,
        artifact_path: response.artifact_path,
        resolved_artifact_path: response.resolved_artifact_path,
        model_kind: response.model_kind,
        feature_count: response.feature_count,
        cache_hit: response.cache_hit,
      });
    } catch (error) {
      if (requestSeq !== preloadSeqRef.current) {
        return;
      }
      const message = error instanceof Error ? error.message : String(error);
      setModelLoadPending(false);
      setModelLoadMessage(`Erreur chargement modele: ${message}`);
      setActiveModelState(null);
      setModelTrace(null);
      logMotorDebug('motor_model_selection_failed', {
        session_id: sessionId,
        model_name: modelName,
        error: message,
      }, 'ERROR');
    }
  }, [hand, logMotorDebug]);

  useEffect(() => {
    let canceled = false;
    void loadMotorModels().catch((error) => {
      if (canceled) {
        return;
      }
      const message = error instanceof Error ? error.message : String(error);
      setModelsStatus(`Erreur chargement modeles: ${message}`);
    });
    return () => {
      canceled = true;
    };
  }, [loadMotorModels]);

  useEffect(() => {
    if (!selectedSessionId || !selectedModelName) {
      setModelLoadPending(false);
      setActiveModelState(null);
      setModelTrace(null);
      setModelLoadMessage('');
      pendingTraceDebugKeyRef.current = '';
      return;
    }
    void preloadSelectedModel(selectedSessionId, selectedModelName);
  }, [preloadSelectedModel, selectedModelName, selectedSessionId]);

  const modelSessionGroups = useMemo(
    () => buildMotorModelSessionGroups(modelOptions, hand),
    [hand, modelOptions]
  );

  const resetAdaptiveTracking = useCallback(() => {
    smoothRef.current = emptyCommands();
    lastSentRef.current = emptyCommands();
    queuedCommandsRef.current = emptyCommands();
    historyRef.current = emptyHistory();
    motionFramesRef.current = [0, 0, 0, 0];
    sideBaselineRef.current = [
      { sum: 0, count: 0 },
      { sum: 0, count: 0 },
      { sum: 0, count: 0 },
      { sum: 0, count: 0 },
    ];
    closeRangeRef.current = [
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    ];
    prevFingerMetricsRef.current = [null, null, null, null];
    sideRangeRef.current = [
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
      { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    ];
    prevLandmarksRef.current = null;
    mismatchRef.current = false;
    lastHintRef.current = '';
    setHandHint('');
  }, []);

  const applyGuidedCalibration = useCallback(() => {
    const openSpread = summarizeCalibration(calibrationStoreRef.current.open_spread);
    const openRelaxed = summarizeCalibration(calibrationStoreRef.current.open_relaxed);
    const fist = summarizeCalibration(calibrationStoreRef.current.fist);
    const thumbFold = summarizeCalibration(calibrationStoreRef.current.thumb_fold);

    const nextProfile: FingerCalibrationProfile[] = [0, 1, 2, 3].map((idx) => {
      const openMetric = Math.min(openSpread[idx].close, openRelaxed[idx].close);
      const closedMetric = idx === 3
        ? Math.max(fist[idx].close, thumbFold[idx].close)
        : fist[idx].close;
      const closeProfile = buildCloseProfile(openMetric, closedMetric, CALIBRATION_MIN_CLOSE_SPAN[idx] ?? 0.16);

      const neutralSide = openRelaxed[idx].side;
      const observedSpread = Math.abs(openSpread[idx].side - neutralSide);
      const observedThumbFold = idx === 3 ? Math.abs(thumbFold[idx].side - neutralSide) * 0.35 : 0;
      const sideSpan = clamp(
        Math.max(CALIBRATION_DEFAULT_SIDE_SPAN[idx] ?? 0.24, observedSpread * 1.2, observedThumbFold),
        0.12,
        0.9
      );

      return {
        closeOpen: closeProfile.closeOpen,
        closeClosed: closeProfile.closeClosed,
        sideCenter: neutralSide,
        sideMin: clamp(neutralSide - sideSpan, -1, 1),
        sideMax: clamp(neutralSide + sideSpan, -1, 1),
      };
    });

    calibrationProfileRef.current = nextProfile;
    setCalibrationReady(true);

    smoothRef.current = emptyCommands();
    historyRef.current = emptyHistory();
    motionFramesRef.current = [0, 0, 0, 0];
    queuedCommandsRef.current = emptyCommands();
    lastSentRef.current = emptyCommands();
    lastSentMsRef.current = 0;
    setLiveCommands(emptyCommands());
    setStatus('Guided calibration applied');
    setCalibrationStatus('Calibration complete. Fixed hand profile active.');
    onEvent?.(`Guided calibration applied for ${hand} hand`);
  }, [hand, onEvent]);

  const flushQueuedCommands = useCallback(() => {
    if (sendingRef.current) {
      return;
    }
    sendingRef.current = true;

    void (async () => {
      try {
        while (pendingSendRef.current) {
          pendingSendRef.current = false;
          const snapshot = queuedCommandsRef.current.map((cmd) => ({
            close: cmd.close,
            side: cmd.side,
          }));
          const cfg = settingsRef.current;

          if (onSendHandVectorBatch) {
            await onSendHandVectorBatch(snapshot, cfg.speed);
          } else {
            for (let i = 0; i < snapshot.length; i += 1) {
              const cmd = snapshot[i];
              await onSendFingerVector(i, cmd.close, cmd.side, cfg.speed);
            }
          }
          lastSentRef.current = snapshot;
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setStatus(`Send error: ${message}`);
        onError?.(message);
      } finally {
        sendingRef.current = false;
      }
    })();
  }, [onError, onSendFingerVector, onSendHandVectorBatch]);

  const flushQueuedMotorTargets = useCallback(() => {
    if (motorTargetsSendingRef.current || !onSendHandMotorTargets) {
      return;
    }
    motorTargetsSendingRef.current = true;

    void (async () => {
      try {
        while (motorTargetsPendingRef.current) {
          motorTargetsPendingRef.current = false;
          const snapshot = queuedMotorTargetsRef.current.slice(0, 8);
          if (snapshot.length !== 8) {
            continue;
          }
          const cfg = settingsRef.current;
          if (cfg.driveEnabled && connected) {
            await onSendHandMotorTargets(snapshot, cfg.speed);
          }
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setStatus(`Inference drive error: ${message}`);
        onError?.(message);
      } finally {
        motorTargetsSendingRef.current = false;
      }
    })();
  }, [connected, onError, onSendHandMotorTargets]);

  const runModelInference = useCallback(
    async (sessionId: string, modelName: string, features: number[]) => {
      if (!sessionId || !modelName) {
        return;
      }
      const requestKey = `${hand}:${sessionId}:${modelName}`;
      const now = Date.now();
      const canTraceModel = Boolean(
        activeModelStateRef.current
        && activeModelStateRef.current.sessionId === sessionId
        && activeModelStateRef.current.modelName === modelName
        && (activeModelStateRef.current.modelKind === 'mlp' || activeModelStateRef.current.modelKind === 'mlp_v2')
      );
      const includeTrace = Boolean(
        traceEnabledRef.current
        && canTraceModel
        && now - lastTraceRequestMsRef.current >= TRACE_REFRESH_INTERVAL_MS
      );
      if (includeTrace) {
        lastTraceRequestMsRef.current = now;
      }
      const shouldLogSelectionTrace = pendingTraceDebugKeyRef.current === requestKey;
      if (shouldLogSelectionTrace) {
        logMotorDebug('motor_inference_dispatch', {
          session_id: sessionId,
          model_name: modelName,
          include_trace: includeTrace,
          feature_count: features.length,
        });
      }
      const response = await apiPost<{
        ok: boolean;
        hand: HandName;
        source_hand: HandName;
        cross_hand_remap: boolean;
        session_id: string;
        model_name: string;
        model_label: string;
        artifact_path: string;
        resolved_artifact_path: string;
        feature_space_remap: boolean;
        cache_hit: boolean;
        model_kind: string;
        feature_count: number;
        trace?: MotorInferenceTrace | null;
        motor_targets_deg: number[];
      }>('/api/ml/motor-infer', {
        hand,
        session_id: sessionId,
        model_name: modelName,
        features,
        include_trace: includeTrace,
      });
      const nextTargets = Array.isArray(response.motor_targets_deg)
        ? response.motor_targets_deg.map((value) => Number(value)).filter((value) => Number.isFinite(value))
        : [];
      if (response.session_id !== sessionId || response.model_name !== modelName) {
        logMotorDebug('motor_inference_selection_mismatch', {
          requested_session_id: sessionId,
          requested_model_name: modelName,
          actual_session_id: response.session_id,
          actual_model_name: response.model_name,
          actual_artifact_path: response.artifact_path,
        }, 'WARN');
      }
      if (response.trace && (response.model_kind === 'mlp' || response.model_kind === 'mlp_v2')) {
        setModelTrace(response.trace);
      } else if (!traceEnabledRef.current) {
        setModelTrace(null);
      }
      setActiveModelState((current) => {
        if (!current || current.sessionId !== sessionId || current.modelName !== modelName) {
          return current;
        }
        return {
          ...current,
          sourceHand: response.source_hand,
          crossHandRemap: Boolean(response.cross_hand_remap),
          featureSpaceRemap: Boolean(response.feature_space_remap),
          artifactPath: response.artifact_path,
          resolvedArtifactPath: response.resolved_artifact_path,
          cacheHit: Boolean(response.cache_hit),
          modelKind: response.model_kind,
          featureCount: Number(response.feature_count || current.featureCount || 0),
          loadedAtMs: Date.now(),
        };
      });
      if (shouldLogSelectionTrace) {
        logMotorDebug('motor_inference_result', {
          requested_session_id: sessionId,
          requested_model_name: modelName,
          actual_session_id: response.session_id,
          actual_model_name: response.model_name,
          source_hand: response.source_hand,
          target_hand: response.hand,
          cross_hand_remap: response.cross_hand_remap,
          feature_space_remap: response.feature_space_remap,
          model_kind: response.model_kind,
          artifact_path: response.artifact_path,
          resolved_artifact_path: response.resolved_artifact_path,
          target_preview: nextTargets.slice(0, 4),
        });
        pendingTraceDebugKeyRef.current = '';
      }
      if (nextTargets.length === 8) {
        setPredictedTargets(nextTargets);
        if (onSendHandMotorTargets) {
          queuedMotorTargetsRef.current = nextTargets.slice(0, 8);
          motorTargetsPendingRef.current = true;
          flushQueuedMotorTargets();
        }
      }
    },
    [flushQueuedMotorTargets, hand, logMotorDebug, onSendHandMotorTargets]
  );

  const stopTeleop = useCallback(async () => {
    runningRef.current = false;
    setRunning(false);

    if (rafRef.current) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }

    const stream = streamRef.current;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }

    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
    }

    const hands = handsRef.current;
    handsRef.current = null;
    if (hands?.close) {
      try {
        await hands.close();
      } catch {
        // Ignore teardown errors.
      }
    }

    pendingFrameRef.current = false;
    sendingRef.current = false;
    pendingSendRef.current = false;
    inferencePendingRef.current = false;
    motorTargetsPendingRef.current = false;
    motorTargetsSendingRef.current = false;
    queuedMotorTargetsRef.current = [];
    calibrationCollectingRef.current = false;
    calibrationModeRef.current = false;
    setCalibrationCollecting(false);
    setCalibrationMode(false);
    setCalibrationProgress(0);
    setHandedness('unknown');
    setHandHint('');
    setPredictedTargets([]);
    setModelTrace(null);
    setStatus('Stopped');
  }, []);

  const drawPreview = useCallback(
    (landmarks: Landmark[] | null) => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video) {
        return;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        return;
      }

      const width = canvas.width;
      const height = canvas.height;
      const FINGER_TIP_IDS = [8, 12, 16, 4];
      const FINGER_NAMES = ['Idx', 'Mid', 'Rng', 'Thb'];
      const BAR_W = 28;
      const BAR_H = 5;

      ctx.clearRect(0, 0, width, height);
      ctx.save();
      if (mirror) {
        ctx.translate(width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, 0, 0, width, height);

      if (landmarks) {
        ctx.strokeStyle = 'rgba(0, 255, 186, 0.85)';
        ctx.lineWidth = 1.5;
        for (const [a, b] of HAND_CONNECTIONS) {
          const pa = landmarks[a];
          const pb = landmarks[b];
          if (!pa || !pb) {
            continue;
          }
          ctx.beginPath();
          ctx.moveTo(pa.x * width, pa.y * height);
          ctx.lineTo(pb.x * width, pb.y * height);
          ctx.stroke();
        }

        ctx.fillStyle = 'rgba(249, 115, 22, 0.95)';
        for (const p of landmarks) {
          ctx.beginPath();
          ctx.arc(p.x * width, p.y * height, 3, 0, Math.PI * 2);
          ctx.fill();
        }

        const palmFrame = computePalmFrame(landmarks);
        if (palmFrame && landmarks.length >= 21) {
          const metrics: (FingerMetrics | null)[] = [0, 1, 2, 3].map(
            (fi) => computeFingerMetrics(landmarks, fi, palmFrame)
          );

          for (let fi = 0; fi < 4; fi += 1) {
            const m = metrics[fi];
            const tip = landmarks[FINGER_TIP_IDS[fi]];
            if (!m || !tip) {
              continue;
            }
            const tx = tip.x * width;
            const ty = tip.y * height - 14;

            ctx.fillStyle = 'rgba(0,0,0,0.65)';
            ctx.fillRect(tx - BAR_W - 2, ty - 12, BAR_W * 2 + 4, 24);

            ctx.fillStyle = '#fff';
            ctx.font = 'bold 9px monospace';
            ctx.textAlign = 'center';
            ctx.fillText(FINGER_NAMES[fi], tx, ty - 3);

            const closeW = clamp(m.close, 0, 1) * BAR_W;
            ctx.fillStyle = 'rgba(239,68,68,0.9)';
            ctx.fillRect(tx - BAR_W, ty + 1, closeW, BAR_H);
            ctx.strokeStyle = 'rgba(255,255,255,0.5)';
            ctx.strokeRect(tx - BAR_W, ty + 1, BAR_W, BAR_H);

            const sideOffset = clamp(m.side, -1, 1) * BAR_W * 0.5;
            ctx.fillStyle = 'rgba(59,130,246,0.9)';
            const sx = sideOffset >= 0 ? tx : tx + sideOffset;
            ctx.fillRect(sx, ty + 7, Math.abs(sideOffset), BAR_H);
            ctx.strokeStyle = 'rgba(255,255,255,0.5)';
            ctx.strokeRect(tx - BAR_W * 0.5, ty + 7, BAR_W, BAR_H);
          }

          const wrist = landmarks[0];
          if (wrist) {
            ctx.fillStyle = 'rgba(0, 255, 186, 0.95)';
            ctx.font = 'bold 12px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(hand.toUpperCase(), wrist.x * width, wrist.y * height + 18);
          }
        }
      }
      ctx.restore();
    },
    [hand, mirror]
  );

  const processLandmarks = useCallback(
    (landmarks: Landmark[] | null, detectedLabel: string) => {
      if (!landmarks || landmarks.length < 21) {
        return;
      }

      const palmFrame = computePalmFrame(landmarks);
      if (!palmFrame) {
        return;
      }
      const poseFeatures = extractPoseFeatures(landmarks as MappingLandmark[]);
      const prevLandmarks = prevLandmarksRef.current;
      const palmAnchorMotion = maxPalmAnchorMotion(landmarks, prevLandmarks);

      const detected = normalizeHandednessLabel(detectedLabel);
      const expectedUserHand = expectedUserHandForRobotHand(hand);
      const oppositeUserHand: 'left' | 'right' = expectedUserHand === 'left' ? 'right' : 'left';
      const wrongHand = detected !== 'unknown' && detected !== expectedUserHand;
      mismatchRef.current = wrongHand;

      if (detected !== 'unknown') {
        const suggestedRobotHand: HandName = detected;
        if (onSuggestHand && suggestedRobotHand !== hand) {
          const now = performance.now();
          if (lastSuggestedHandRef.current !== suggestedRobotHand || now - lastSuggestAtRef.current > 1500) {
            lastSuggestedHandRef.current = suggestedRobotHand;
            lastSuggestAtRef.current = now;
            onSuggestHand(suggestedRobotHand, detected);
          }
        } else if (suggestedRobotHand === hand) {
          lastSuggestedHandRef.current = suggestedRobotHand;
        }
      }

      let hint = '';
      if (detected === 'unknown') {
        hint = `Main non detectee. Montre ta main ${expectedUserHand} pour controler ${hand}.`;
      } else if (wrongHand) {
        hint = `Main ${detected} detectee. Pour controler ${hand}, montre ta main ${expectedUserHand} (pas ${oppositeUserHand}).`;
      } else {
        hint = `OK: main ${detected} detectee pour controler ${hand}.`;
      }

      if (hint !== lastHintRef.current) {
        lastHintRef.current = hint;
        setHandHint(hint);
        if (wrongHand || detected === 'unknown') {
          const now = performance.now();
          if (now - lastHintAtRef.current > 1200) {
            lastHintAtRef.current = now;
            onEvent?.(hint);
          }
        }
      }

      const sideSign = detected === 'unknown' ? 1 : detected === expectedUserHand ? 1 : -1;

      const next: FingerCommand[] = smoothRef.current.map((cmd) => ({ close: cmd.close, side: cmd.side }));
      while (next.length < 4) {
        next.push({ close: 0, side: 0 });
      }
      const calibrationClose: number[] = [Number.NaN, Number.NaN, Number.NaN, Number.NaN];
      const calibrationSide: number[] = [Number.NaN, Number.NaN, Number.NaN, Number.NaN];
      const nextMetrics: Array<{ close: number; side: number } | null> = [null, null, null, null];
      const cfg = settingsRef.current;
      const alpha = clamp(cfg.smoothing, 0.05, 0.95);
      const activeCalibrationProfile = calibrationProfileRef.current;
      let maxIntrinsicMotion = 0;

      for (const finger of FINGERS) {
        const mcpLm = landmarks[finger.mcp];
        const pipLm = landmarks[finger.pip];
        const tipLm = landmarks[finger.tip];
        if (!mcpLm || !pipLm || !tipLm) {
          continue;
        }
        const prev = smoothRef.current[finger.id];
        const metrics = computeFingerMetrics(landmarks, finger.id, palmFrame);
        if (!metrics) {
          continue;
        }

        const closeMetric = metrics.close;
        const sideMetric = metrics.side;
        nextMetrics[finger.id] = { close: closeMetric, side: sideMetric };

        const prevMetric = prevFingerMetricsRef.current[finger.id];
        const intrinsicMotion = prevMetric
          ? Math.max(
            Math.abs(closeMetric - prevMetric.close),
            Math.abs(sideMetric - prevMetric.side)
          )
          : Number.POSITIVE_INFINITY;
        if (Number.isFinite(intrinsicMotion)) {
          maxIntrinsicMotion = Math.max(maxIntrinsicMotion, intrinsicMotion);
        }
        const wristOnlyMotion =
          palmAnchorMotion >= WRIST_ONLY_PALM_MOTION_THRESHOLD
          && intrinsicMotion < Math.max(0.004, cfg.motionThreshold * 0.9);
        if (wristOnlyMotion) {
          smoothRef.current[finger.id] = { close: prev.close, side: prev.side };
          next[finger.id] = { close: prev.close, side: prev.side };
          continue;
        }

        let closeNorm = 0;
        let sideNorm = 0;
        const fingerCalibration = activeCalibrationProfile?.[finger.id] ?? null;
        if (fingerCalibration) {
          closeNorm = mapCloseMetric(closeMetric, fingerCalibration);
          sideNorm = clamp(mapSideMetric(sideMetric, fingerCalibration) * cfg.sideGain * sideSign, -1, 1);
        } else {
          const closeRange = closeRangeRef.current[finger.id];
          updateAdaptiveRange(closeRange, closeMetric, 0.035);
          const closeSpan = Math.max(0.12, closeRange.max - closeRange.min);
          closeNorm = clamp((closeMetric - closeRange.min) / closeSpan, 0, 1);

          const baseline = sideBaselineRef.current[finger.id];
          if (closeNorm < 0.35) {
            if (baseline.count === 0) {
              baseline.sum = sideMetric;
            } else {
              baseline.sum = baseline.sum * 0.985 + sideMetric * 0.015;
            }
            baseline.count += 1;
          }
          const sideCenter = baseline.count > 0 ? baseline.sum : sideMetric;
          const centeredSide = sideMetric - sideCenter;

          const sideRange = sideRangeRef.current[finger.id];
          updateAdaptiveRange(sideRange, centeredSide, 0.035);
          const observedAbs = Math.max(Math.abs(sideRange.min), Math.abs(sideRange.max));
          const denom = Math.max(0.12, observedAbs);
          sideNorm = clamp((centeredSide / denom) * cfg.sideGain * sideSign, -1, 1);
        }
        calibrationClose[finger.id] = closeMetric;
        calibrationSide[finger.id] = sideMetric;

        const closeMinDeg = Math.min(cfg.openCommandDeg, cfg.closeCommandDeg);
        const closeMaxDeg = Math.max(cfg.openCommandDeg, cfg.closeCommandDeg);
        const rawCloseDeg = closeMinDeg + closeNorm * (closeMaxDeg - closeMinDeg);
        const rawSideDeg = clamp(sideNorm * cfg.sideMaxDeg, -cfg.sideMaxDeg, cfg.sideMaxDeg);

        const closeDeltaRaw = Math.abs(rawCloseDeg - prev.close);
        const sideDeltaRaw = Math.abs(rawSideDeg - prev.side);
        const motionByMetrics = intrinsicMotion >= cfg.motionThreshold;
        const motionByCmd = closeDeltaRaw >= Math.max(3, cfg.closeDeadbandDeg * 1.25)
          || sideDeltaRaw >= Math.max(4, cfg.sideDeadbandDeg * 1.25);
        if (motionByMetrics || motionByCmd) {
          motionFramesRef.current[finger.id] = Math.min(20, motionFramesRef.current[finger.id] + 1);
        } else {
          motionFramesRef.current[finger.id] = Math.max(0, motionFramesRef.current[finger.id] - 1);
        }
        const stableFrames = motionFramesRef.current[finger.id];

        const history = historyRef.current[finger.id];
        pushWindow(history.close, rawCloseDeg, FILTER_WINDOW);
        pushWindow(history.side, rawSideDeg, FILTER_WINDOW);
        const filteredCloseRaw = median(history.close);
        const filteredSideRaw = median(history.side);

        const smoothClose = prev.close + (filteredCloseRaw - prev.close) * alpha;
        const smoothSide = prev.side + (filteredSideRaw - prev.side) * alpha;

        const steppedClose = prev.close + clamp(smoothClose - prev.close, -MAX_STEP_PER_FRAME_DEG, MAX_STEP_PER_FRAME_DEG);
        const steppedSide = prev.side + clamp(smoothSide - prev.side, -MAX_STEP_PER_FRAME_DEG, MAX_STEP_PER_FRAME_DEG);

        const closeDelta = Math.abs(steppedClose - prev.close);
        const sideDelta = Math.abs(steppedSide - prev.side);
        const largeMotion = closeDelta >= LARGE_MOVE_BYPASS_DEG || sideDelta >= LARGE_MOVE_BYPASS_DEG;

        let filteredClose = steppedClose;
        let filteredSide = steppedSide;

        if (!largeMotion && stableFrames < MOTION_FRAMES_REQUIRED) {
          filteredClose = prev.close;
          filteredSide = prev.side;
        } else {
          if (closeDelta < cfg.closeDeadbandDeg) {
            filteredClose = prev.close;
          }
          if (sideDelta < cfg.sideDeadbandDeg) {
            filteredSide = prev.side;
          }
        }

        if (Math.abs(filteredClose - cfg.openCommandDeg) <= CLOSE_SNAP_DEG) {
          filteredClose = cfg.openCommandDeg;
        } else if (Math.abs(filteredClose - cfg.closeCommandDeg) <= CLOSE_SNAP_DEG) {
          filteredClose = cfg.closeCommandDeg;
        }
        if (Math.abs(filteredSide) < cfg.sideDeadbandDeg * 0.8) {
          filteredSide = 0;
        }

        filteredClose = clamp(filteredClose, closeMinDeg, closeMaxDeg);
        filteredSide = clamp(filteredSide, -cfg.sideMaxDeg, cfg.sideMaxDeg);

        smoothRef.current[finger.id] = { close: filteredClose, side: filteredSide };
        next[finger.id] = { close: filteredClose, side: filteredSide };
      }

      if (calibrationModeRef.current && calibrationCollectingRef.current) {
        const validCalibration = calibrationClose.every((v) => Number.isFinite(v))
          && calibrationSide.every((v) => Number.isFinite(v));
        const stepCfg = CALIBRATION_STEPS[calibrationStepRef.current];
        const stableForCalibration = palmAnchorMotion <= CALIBRATION_MAX_PALM_MOTION
          && maxIntrinsicMotion <= CALIBRATION_MAX_INTRINSIC_MOTION;
        if (validCalibration && stepCfg && stableForCalibration && !wrongHand) {
          const accs = calibrationStoreRef.current[stepCfg.key];
          for (let i = 0; i < 4; i += 1) {
            accs[i].close.push(calibrationClose[i]);
            accs[i].side.push(calibrationSide[i]);
          }

          const sampleCount = calibrationSampleCount(accs);
          if (sampleCount % 2 === 0 || sampleCount >= CALIBRATION_SAMPLES) {
            setCalibrationProgress(Math.round((sampleCount / CALIBRATION_SAMPLES) * 100));
          }

          if (sampleCount >= CALIBRATION_SAMPLES) {
            calibrationCollectingRef.current = false;
            setCalibrationCollecting(false);
            setCalibrationProgress(100);

            const nextStep = calibrationStepRef.current + 1;
            if (nextStep < CALIBRATION_STEPS.length) {
              calibrationStepRef.current = nextStep;
              setCalibrationStep(nextStep);
              setCalibrationProgress(0);
              setCalibrationStatus(
                `Step ${nextStep + 1}/${CALIBRATION_STEPS.length}: ${CALIBRATION_STEPS[nextStep].title}`
              );
            } else {
              applyGuidedCalibration();
              calibrationModeRef.current = false;
              setCalibrationMode(false);
              calibrationStepRef.current = 0;
              setCalibrationStep(0);
              setCalibrationProgress(0);
            }
          }
        }
      }
      const lastMetrics = prevFingerMetricsRef.current;
      prevFingerMetricsRef.current = nextMetrics.map((snapshot, idx) => snapshot ?? lastMetrics[idx]);
      prevLandmarksRef.current = landmarks.map((p) => ({ x: p.x, y: p.y, z: p.z }));

      const now = performance.now();
      if (now - lastUiUpdateMsRef.current > 45) {
        lastUiUpdateMsRef.current = now;
        setLiveCommands(next);
      }

      if (
        controlModeRef.current === 'inference'
        && poseFeatures
        && selectedSessionIdRef.current
        && selectedModelNameRef.current
        && !calibrationModeRef.current
        && !mismatchRef.current
        && now - lastInferenceMsRef.current >= cfg.sendIntervalMs
        && !inferencePendingRef.current
      ) {
        inferencePendingRef.current = true;
        lastInferenceMsRef.current = now;
        void runModelInference(selectedSessionIdRef.current, selectedModelNameRef.current, poseFeatures).catch((err) => {
          const message = err instanceof Error ? err.message : String(err);
          setStatus(`Inference error: ${message}`);
          onError?.(message);
        }).finally(() => {
          inferencePendingRef.current = false;
        });
      }

      if (controlModeRef.current === 'inference') {
        if (!selectedSessionIdRef.current || !selectedModelNameRef.current) {
          setStatus('Choisis un modele IA pour lancer l inference.');
        }
        return;
      }
      if (!cfg.driveEnabled || !connected) {
        return;
      }
      if (calibrationModeRef.current) {
        return;
      }
      if (mismatchRef.current) {
        return;
      }
      if (now - lastSentMsRef.current < cfg.sendIntervalMs) {
        return;
      }

      let changed = false;
      for (const finger of FINGERS) {
        const cur = next[finger.id];
        const prev = lastSentRef.current[finger.id];
        if (
          Math.abs(cur.close - prev.close) > cfg.sendDeadbandDeg
          || Math.abs(cur.side - prev.side) > cfg.sendDeadbandDeg
        ) {
          changed = true;
          break;
        }
      }
      if (!changed) {
        return;
      }

      queuedCommandsRef.current = next.map((cmd) => ({ close: cmd.close, side: cmd.side }));
      pendingSendRef.current = true;
      lastSentMsRef.current = now;
      flushQueuedCommands();
    },
    [applyGuidedCalibration, connected, flushQueuedCommands, hand, onError, onEvent, onSuggestHand, runModelInference]
  );

  useEffect(() => {
    drawPreviewRef.current = drawPreview;
  }, [drawPreview]);

  useEffect(() => {
    processLandmarksRef.current = processLandmarks;
  }, [processLandmarks]);

  const startTeleop = useCallback(async () => {
    if (runningRef.current) {
      return;
    }
    if (!connected) {
      const msg = 'Connect controller before starting MediaPipe teleop.';
      setStatus(msg);
      onError?.(msg);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      const msg = 'Webcam API not available in this browser.';
      setStatus(msg);
      onError?.(msg);
      return;
    }

    try {
      setStatus('Loading MediaPipe...');
      await loadScript(HANDS_CDN);
      if (!window.Hands) {
        throw new Error('MediaPipe Hands runtime unavailable after load.');
      }

      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas) {
        throw new Error('Video/canvas not ready.');
      }

      const hands = new window.Hands({
        locateFile: (file: string) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
      });

      hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.6,
        minTrackingConfidence: 0.55,
      });

      hands.onResults((results: MediaPipeResults) => {
        try {
          const landmarks = Array.isArray(results.multiHandLandmarks) ? results.multiHandLandmarks[0] ?? null : null;
          const label = extractLabel(results);
          const normalized = mediaPipeLabelToUserHand(normalizeHandednessLabel(label));
          setHandedness(normalized);
          drawPreviewRef.current(landmarks);
          processLandmarksRef.current(landmarks, normalized);
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          setStatus(`Tracking error: ${message}`);
        }
      });

      handsRef.current = hands;
      resetAdaptiveTracking();

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 960 },
          height: { ideal: 540 },
        },
        audio: false,
      });

      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();

      runningRef.current = true;
      setRunning(true);
      setStatus('Tracking hand...');
      onEvent?.(`MediaPipe teleop started for ${hand} hand`);

      const loop = async () => {
        if (!runningRef.current) {
          return;
        }
        const localVideo = videoRef.current;
        const localHands = handsRef.current;
        if (localVideo && localHands && localVideo.readyState >= 2 && !pendingFrameRef.current) {
          pendingFrameRef.current = true;
          try {
            await localHands.send({ image: localVideo });
          } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            setStatus(`Tracking error: ${message}`);
          } finally {
            pendingFrameRef.current = false;
          }
        }
        rafRef.current = window.requestAnimationFrame(() => {
          void loop();
        });
      };

      void loop();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setStatus(`Failed: ${message}`);
      onError?.(message);
      await stopTeleop();
    }
  }, [connected, drawPreview, hand, onError, onEvent, processLandmarks, resetAdaptiveTracking, stopTeleop]);

  const beginGuidedCalibration = useCallback(async () => {
    if (!connected) {
      const msg = 'Connect controller before calibration.';
      setStatus(msg);
      onError?.(msg);
      return;
    }

    if (!runningRef.current) {
      await startTeleop();
      if (!runningRef.current) {
        return;
      }
    }

    resetAdaptiveTracking();
    calibrationStoreRef.current = makeCalibrationStore();
    calibrationCollectingRef.current = false;
    setCalibrationCollecting(false);
    calibrationModeRef.current = true;
    setCalibrationMode(true);
    calibrationStepRef.current = 0;
    setCalibrationStep(0);
    setCalibrationProgress(0);
    setCalibrationStatus(`Step 1/${CALIBRATION_STEPS.length}: ${CALIBRATION_STEPS[0].title}`);
    setStatus('Guided calibration started (commands paused)');
    onEvent?.(`Guided calibration started for ${hand} hand`);
  }, [connected, hand, onError, onEvent, resetAdaptiveTracking, startTeleop]);

  const cancelGuidedCalibration = useCallback(
    (reason = 'Guided calibration canceled.') => {
      calibrationCollectingRef.current = false;
      setCalibrationCollecting(false);
      calibrationModeRef.current = false;
      setCalibrationMode(false);
      calibrationStepRef.current = 0;
      setCalibrationStep(0);
      setCalibrationProgress(0);
      setCalibrationStatus(reason);
      setStatus(reason);
    },
    []
  );

  const captureCalibrationStep = useCallback(() => {
    if (!calibrationModeRef.current) {
      return;
    }

    const stepCfg = CALIBRATION_STEPS[calibrationStepRef.current];
    if (!stepCfg) {
      return;
    }

    calibrationStoreRef.current[stepCfg.key] = makeCalibrationSeries();
    calibrationCollectingRef.current = true;
    setCalibrationCollecting(true);
    setCalibrationProgress(0);
    setCalibrationStatus(`Capturing: ${stepCfg.title}. Hold the pose steady.`);
  }, []);

  useEffect(() => {
    return () => {
      void stopTeleop();
    };
  }, [stopTeleop]);

  useEffect(() => {
    if (!connected && runningRef.current) {
      void stopTeleop();
    }
  }, [connected, stopTeleop]);

  const statusClass = useMemo(() => {
    if (!running) {
      return 'warn';
    }
    if (driveEnabled) {
      return 'ok';
    }
    return 'neutral';
  }, [driveEnabled, running]);

  const currentCalibrationStep = calibrationMode ? CALIBRATION_STEPS[calibrationStep] : null;

  return (
    <div className="teleop-panel">
      <div className="teleop-head">
        <div>
          <h3>MediaPipe Teleop</h3>
          <p>{controlMode === 'direct'
            ? 'Contrôle direct par webcam: ferme avec tes doigts (`close`) et déplace latéralement (`side`).'
            : 'Inference IA par webcam: le modele predit directement les 8 targets moteurs.'}
          </p>
        </div>
        <span className={`pill ${statusClass}`}>{status}</span>
      </div>

      <div className="teleop-calib-box">
        <div className="teleop-calib-head">
          <strong>Mode de controle</strong>
          <span className="inline-note">{modelsStatus}</span>
        </div>
        <div className="row compact">
          <button type="button" className={controlMode === 'direct' ? '' : 'secondary'} onClick={() => setControlMode('direct')}>
            Mapping direct
          </button>
          <button type="button" className={controlMode === 'inference' ? '' : 'secondary'} onClick={() => setControlMode('inference')} disabled={modelOptions.length === 0}>
            Inference IA
          </button>
          <button type="button" className="secondary" onClick={() => void loadMotorModels()}>
            Refresh modeles
          </button>
        </div>
        {controlMode === 'inference' && (
          <div className="teleop-calib-body">
            <label className="checkbox-row">
              <input type="checkbox" checked={traceEnabled} onChange={(e) => setTraceEnabled(e.target.checked)} />
              Trace MLP live (plus lent)
            </label>
            <label className="teleop-model-picker">
              <span className="teleop-model-picker-head">
                <strong>Modele IA</strong>
                <span>{selectedModelOption?.modelLabel || activeModelState?.modelLabel || 'Selection manuelle'}</span>
              </span>
              <div className="teleop-model-select-wrap">
                <select
                  className="teleop-model-select"
                  value={selectedSessionId && selectedModelName ? `${selectedSessionId}::${selectedModelName}` : ''}
                  onChange={(event) => {
                    const [sessionId, modelName] = String(event.target.value || '').split('::');
                    setSelectedSessionId(sessionId || '');
                    setSelectedModelName(modelName || '');
                    setModelLoadMessage('');
                    setModelTrace(null);
                    logMotorDebug('motor_model_selection_changed', {
                      session_id: sessionId || '',
                      model_name: modelName || '',
                    });
                  }}
                >
                  <option value="">Choisir un modele</option>
                  {modelSessionGroups.map((session) => (
                    <optgroup
                      key={session.sessionId}
                      label={`${session.isBestSession ? '👑 ' : ''}${new Date(session.createdAt).toLocaleString('fr-FR')} · ${session.sampleCount} samples · best val ${session.bestValidationMae?.toFixed(2) ?? 'n/a'}`}
                    >
                      {session.models.map((option) => (
                        <option key={`${option.sessionId}-${option.modelName}`} value={`${option.sessionId}::${option.modelName}`}>
                          {`${option.hand.toUpperCase()} · Top ${option.rank} · ${option.modelLabel} · val ${option.validationMae?.toFixed(2) ?? 'n/a'} · test ${option.testMae?.toFixed(2) ?? 'n/a'}`}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </div>
            </label>
            {(modelLoadPending || modelLoadMessage) && (
              <div className="teleop-model-status-card">
                {modelLoadPending && (
                  <div className="esp32-loader-row">
                    <span className="setup-spinner" />
                    <span className="inline-note">Chargement du modele selectionne...</span>
                  </div>
                )}
                {modelLoadMessage && <div className="inline-note">{modelLoadMessage}</div>}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="teleop-calib-box">
        <div className="teleop-calib-head">
          <strong>Guided Calibration</strong>
          <span className="inline-note">{calibrationStatus}</span>
        </div>
        {calibrationReady && !currentCalibrationStep && (
          <div className="inline-note ok-note">
            Profil calibre actif: les plages `close/side` sont maintenant fixes et ne derivent plus.
          </div>
        )}
        {currentCalibrationStep ? (
          <div className="teleop-calib-body">
            <div className="teleop-calib-step">
              <strong>
                Step {calibrationStep + 1}/{CALIBRATION_STEPS.length}: {currentCalibrationStep.title}
              </strong>
              <span>{currentCalibrationStep.hint}</span>
            </div>
            <div className="row compact">
              <button type="button" onClick={captureCalibrationStep} disabled={calibrationCollecting}>
                {calibrationCollecting ? `Capturing ${calibrationProgress}%` : 'Capture This Pose'}
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => cancelGuidedCalibration('Guided calibration canceled by user.')}
                disabled={calibrationCollecting}
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <div className="row compact">
            <button type="button" className="secondary" onClick={() => void beginGuidedCalibration()} disabled={!connected}>
              {calibrationReady ? 'Recalibrate Hand' : 'Start Guided Calibration'}
            </button>
            <span className="inline-note">4 poses: open spread, open relaxed, fist, thumb fold.</span>
          </div>
        )}
      </div>

      <div className="teleop-controls">
        <button
          type="button"
          onClick={() => {
            if (running) {
              void stopTeleop();
            } else {
              void startTeleop();
            }
          }}
          disabled={!connected && !running}
        >
          {running ? 'Stop Camera' : 'Start Camera'}
        </button>

        <label className="checkbox-row">
          <input type="checkbox" checked={driveEnabled} onChange={(e) => setDriveEnabled(e.target.checked)} />
          Drive motors
        </label>

        <label className="checkbox-row">
          <input type="checkbox" checked={mirror} onChange={(e) => setMirror(e.target.checked)} />
          Mirror preview
        </label>

        <button
          type="button"
          className="secondary"
          onClick={() => {
            resetAdaptiveTracking();
            setStatus('Tracking recentered');
          }}
          disabled={!running || calibrationCollecting}
        >
          Recenter Mapping
        </button>

        <label>
          Interval (ms)
          <input
            type="number"
            min={30}
            max={300}
            value={sendIntervalMs}
            onChange={(e) => setSendIntervalMs(clamp(Number(e.target.value) || 55, 30, 300))}
          />
        </label>

        <label>
          Smooth
          <input
            type="number"
            min={0.05}
            max={0.95}
            step={0.01}
            value={smoothing}
            onChange={(e) => setSmoothing(clamp(Number(e.target.value) || 0.28, 0.05, 0.95))}
          />
        </label>

        <label>
          Noise close (deg)
          <input
            type="number"
            min={0}
            max={12}
            step={0.2}
            value={closeDeadbandDeg}
            onChange={(e) => setCloseDeadbandDeg(clamp(Number(e.target.value) || 2.6, 0, 12))}
          />
        </label>

        <label>
          Noise side (deg)
          <input
            type="number"
            min={0}
            max={14}
            step={0.2}
            value={sideDeadbandDeg}
            onChange={(e) => setSideDeadbandDeg(clamp(Number(e.target.value) || 3.8, 0, 14))}
          />
        </label>

        <div className="teleop-inline-control">
          <label>
            Send threshold (deg)
            <input
              type="number"
              min={0.5}
              max={12}
              step={0.1}
              value={sendDeadbandDeg}
              onChange={(e) => setSendDeadbandDeg(clamp(Number(e.target.value) || 2.4, 0.5, 12))}
            />
          </label>

          <label className="teleop-range-control">
            <span className="teleop-range-head">
              <span>Speed</span>
              <strong className="teleop-range-value">{teleopSpeed}</strong>
            </span>
            <input
              type="range"
              min={1}
              max={200}
              step={1}
              value={teleopSpeed}
              onChange={(e) => setTeleopSpeed(clampSpeed(Number(e.target.value)))}
            />
          </label>
        </div>

        <label>
          Motion threshold
          <input
            type="number"
            min={0.002}
            max={0.06}
            step={0.001}
            value={motionThreshold}
            onChange={(e) => setMotionThreshold(clamp(Number(e.target.value) || 0.012, 0.002, 0.06))}
          />
        </label>

        <label>
          Max side (deg)
          <input
            type="number"
            min={40}
            max={150}
            value={sideMaxDeg}
            onChange={(e) => setSideMaxDeg(clamp(Number(e.target.value) || 120, 40, 150))}
          />
        </label>

        <label>
          Side gain
          <input
            type="number"
            min={0.5}
            max={4}
            step={0.1}
            value={sideGain}
            onChange={(e) => setSideGain(clamp(Number(e.target.value) || 2.0, 0.5, 4))}
          />
        </label>
      </div>

      <div className="teleop-stage">
        <div className="teleop-visual-stack">
          <div className="teleop-video-wrap">
            <video ref={videoRef} playsInline muted className="teleop-video-hidden" />
            <canvas ref={canvasRef} width={640} height={360} className="teleop-canvas" />
          </div>
          {controlMode === 'inference' && traceEnabled && (
            <MotorInferenceTracePanel
              title="Trace MLP"
              trace={modelTrace}
              predictedTargets={predictedTargets}
              emptyLabel={
                activeModelState && activeModelState.modelKind !== 'mlp' && activeModelState.modelKind !== 'mlp_v2'
                  ? `Visualisation detaillee reservee aux modeles MLP. Modele actif: ${activeModelState.modelKind}.`
                  : 'La trace MLP apparaitra ici des qu une prediction IA sera calculee.'
              }
            />
          )}
        </div>
        <div className="teleop-meta">
          <div className={`inline-note ${mismatchRef.current || handedness === 'unknown' ? 'warn-note' : 'ok-note'}`}>
            {handHint || 'Show your hand in camera to start teleop mapping.'}
          </div>
          {controlMode === 'direct' && (
            <div className="teleop-grid">
              {FINGERS.map((finger) => {
                const cmd = liveCommands[finger.id] ?? { close: 0, side: 0 };
                return (
                  <div key={finger.id} className="teleop-chip">
                    <strong>{finger.label}</strong>
                    <span>Close: {cmd.close.toFixed(1)}°</span>
                    <span>Side: {cmd.side.toFixed(1)}°</span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
