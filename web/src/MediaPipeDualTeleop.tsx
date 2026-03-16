import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiGet, apiPost, type HandName } from './api';
import { extractPoseFeatures } from './handPoseModel';
import { computeFingerMetrics, computePalmFrame, type FingerMetrics } from './mediapipeMapping';
import MotorInferenceTracePanel, { type MotorInferenceTrace } from './MotorInferenceTracePanel';

interface MediaPipeDualTeleopProps {
  connected: boolean;
  speed: number;
  openCommandDeg: number;
  closeCommandDeg: number;
  onSendHandVectorBatch: (hand: HandName, vectors: FingerCommand[], speed: number) => Promise<void>;
  onSendDualHandVectorBatch?: (leftVectors: FingerCommand[], rightVectors: FingerCommand[], speed: number) => Promise<void>;
  onSendHandMotorTargets?: (hand: HandName, targetsDeg: number[], speed: number) => Promise<void>;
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

interface FingerCommand {
  close: number;
  side: number;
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

type CameraHand = 'left' | 'right' | 'unknown';

const HANDS_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js';
const TRACE_REFRESH_INTERVAL_MS = 160;
const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const scriptCache = new Map<string, Promise<void>>();

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function clampSpeed(value: number): number {
  return Math.max(1, Math.min(200, Math.round(Number(value) || 1)));
}

function emptyCommands(): FingerCommand[] {
  return [
    { close: 0, side: 0 },
    { close: 0, side: 0 },
    { close: 0, side: 0 },
    { close: 0, side: 0 },
  ];
}

interface AdaptiveRange {
  min: number;
  max: number;
}

interface SideBaseline {
  sum: number;
  count: number;
}

interface MetricSnapshot {
  close: number;
  side: number;
}

type PalmAnchors = [Landmark, Landmark, Landmark, Landmark];

interface FingerAdaptiveState {
  closeRange: AdaptiveRange[];
  sideRange: AdaptiveRange[];
  sideBaseline: SideBaseline[];
  lastMetrics: Array<MetricSnapshot | null>;
  lastPalmAnchors: PalmAnchors | null;
}

function makeAdaptiveRanges(): AdaptiveRange[] {
  return [
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
    { min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY },
  ];
}

function makeSideBaselines(): SideBaseline[] {
  return [
    { sum: 0, count: 0 },
    { sum: 0, count: 0 },
    { sum: 0, count: 0 },
    { sum: 0, count: 0 },
  ];
}

function makeFingerAdaptiveState(): FingerAdaptiveState {
  return {
    closeRange: makeAdaptiveRanges(),
    sideRange: makeAdaptiveRanges(),
    sideBaseline: makeSideBaselines(),
    lastMetrics: [null, null, null, null],
    lastPalmAnchors: null,
  };
}

function makeAdaptiveStateByHand(): Record<HandName, FingerAdaptiveState> {
  return {
    left: makeFingerAdaptiveState(),
    right: makeFingerAdaptiveState(),
  };
}

function updateAdaptiveRange(range: AdaptiveRange, value: number, margin = 0.03): void {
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

function cloneLandmark(point: Landmark): Landmark {
  return { x: point.x, y: point.y, z: point.z };
}

function buildPalmAnchors(landmarks: Landmark[]): PalmAnchors | null {
  const wrist = landmarks[0];
  const indexMcp = landmarks[5];
  const middleMcp = landmarks[9];
  const pinkyMcp = landmarks[17];
  if (!wrist || !indexMcp || !middleMcp || !pinkyMcp) {
    return null;
  }
  return [cloneLandmark(wrist), cloneLandmark(indexMcp), cloneLandmark(middleMcp), cloneLandmark(pinkyMcp)];
}

function landmarkDistance(a: Landmark, b: Landmark): number {
  const dx = (a.x ?? 0) - (b.x ?? 0);
  const dy = (a.y ?? 0) - (b.y ?? 0);
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function palmAnchorMotion(current: PalmAnchors | null, previous: PalmAnchors | null): number {
  if (!current || !previous) {
    return 0;
  }
  let maxValue = 0;
  for (let i = 0; i < current.length; i += 1) {
    maxValue = Math.max(maxValue, landmarkDistance(current[i], previous[i]));
  }
  return maxValue;
}

const FINGER_INTRINSIC_MOTION_THRESHOLD = 0.012;
const WRIST_ONLY_PALM_MOTION_THRESHOLD = 0.02;

function mediaPipeLabelToUserHand(label: CameraHand): CameraHand {
  if (label === 'left') {
    return 'right';
  }
  if (label === 'right') {
    return 'left';
  }
  return 'unknown';
}

function userToRobotHand(userHand: CameraHand): HandName | null {
  if (userHand === 'left') {
    return 'left';
  }
  if (userHand === 'right') {
    return 'right';
  }
  return null;
}

function parseCameraHandLabel(raw: unknown): CameraHand {
  if (!raw) {
    return 'unknown';
  }
  if (typeof raw === 'string') {
    const t = raw.trim().toLowerCase();
    if (t.startsWith('left')) {
      return 'left';
    }
    if (t.startsWith('right')) {
      return 'right';
    }
    return 'unknown';
  }

  if (Array.isArray(raw) && raw.length > 0) {
    return parseCameraHandLabel(raw[0]);
  }

  if (typeof raw === 'object') {
    const obj = raw as { label?: unknown; classification?: Array<{ label?: string }> };
    if (typeof obj.label === 'string') {
      return parseCameraHandLabel(obj.label);
    }
    if (Array.isArray(obj.classification) && obj.classification[0]?.label) {
      return parseCameraHandLabel(obj.classification[0].label);
    }
  }

  return 'unknown';
}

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
        modelLabel: String(model.model_label || model.model_name || 'Model'),
        createdAt: String(model.created_at || ''),
        sampleCount: Number(model.sample_count ?? 0),
        selected: Boolean(model.selected),
        validationMae: Number.isFinite(Number(model.validation_mae)) ? Number(model.validation_mae) : null,
        testMae: Number.isFinite(Number(model.test_mae)) ? Number(model.test_mae) : null,
      };
    })
    .sort((a, b) => {
      const sameHandDiff = Number(b.hand === hand) - Number(a.hand === hand);
      if (sameHandDiff !== 0) {
        return sameHandDiff;
      }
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
      models: [{ ...option, rank: 0 }],
      isBestSession: false,
    });
  });

  const sessions = Array.from(grouped.values()).map((session) => {
    const models = [...session.models].sort((a, b) => compareModelOptions(a, b, hand));
    const ranked = models.map((item, index) => ({ ...item, rank: index + 1 }));
    const best = ranked[0];
    return {
      ...session,
      models: ranked,
      bestValidationMae: Number.isFinite(Number(best?.validationMae)) ? Number(best.validationMae) : null,
      bestTestMae: Number.isFinite(Number(best?.testMae)) ? Number(best.testMae) : null,
    };
  });

  const bestSessionId = [...sessions].sort((a, b) => {
    const valDiff = metricSortValue(a.bestValidationMae) - metricSortValue(b.bestValidationMae);
    if (Math.abs(valDiff) > 1e-9) {
      return valDiff;
    }
    const testDiff = metricSortValue(a.bestTestMae) - metricSortValue(b.bestTestMae);
    if (Math.abs(testDiff) > 1e-9) {
      return testDiff;
    }
    return b.createdAt.localeCompare(a.createdAt);
  })[0]?.sessionId;

  return sessions
    .map((session) => ({
      ...session,
      isBestSession: session.sessionId === bestSessionId,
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
      return b.createdAt.localeCompare(a.createdAt);
    });
}

function computeFingerCommands(
  landmarks: Landmark[],
  robotHand: HandName,
  previous: FingerCommand[],
  adaptiveState: FingerAdaptiveState,
  options: {
    openCommandDeg: number;
    closeCommandDeg: number;
    sideMaxDeg: number;
    sideGain: number;
    smoothing: number;
  },
): FingerCommand[] {
  const {
    openCommandDeg,
    closeCommandDeg,
    sideMaxDeg,
    sideGain,
    smoothing,
  } = options;
  if (!Array.isArray(landmarks) || landmarks.length < 21) {
    return previous.map((cmd) => ({ close: cmd.close, side: cmd.side }));
  }
  const anchors = buildPalmAnchors(landmarks);
  const palmMotion = palmAnchorMotion(anchors, adaptiveState.lastPalmAnchors);
  const palmFrame = computePalmFrame(landmarks);
  if (!palmFrame) {
    return previous.map((cmd) => ({ close: cmd.close, side: cmd.side }));
  }

  const closeMin = Math.min(openCommandDeg, closeCommandDeg);
  const closeMax = Math.max(openCommandDeg, closeCommandDeg);
  const alpha = clamp(smoothing, 0.05, 0.95);

  const next = [0, 1, 2, 3].map((idx) => {
    const prev = previous[idx] ?? { close: 0, side: 0 };
    const metrics = computeFingerMetrics(landmarks, idx, palmFrame);
    if (!metrics) {
      return { close: prev.close, side: prev.side };
    }

    const closeMetric = metrics.close;

    const prevMetric = adaptiveState.lastMetrics[idx];
    const intrinsicMotion = prevMetric
      ? Math.max(
        Math.abs(closeMetric - prevMetric.close),
        Math.abs(metrics.side - prevMetric.side)
      )
      : Number.POSITIVE_INFINITY;
    adaptiveState.lastMetrics[idx] = { close: closeMetric, side: metrics.side };
    const wristOnlyMotion =
      palmMotion >= WRIST_ONLY_PALM_MOTION_THRESHOLD
      && intrinsicMotion < FINGER_INTRINSIC_MOTION_THRESHOLD;
    if (wristOnlyMotion) {
      return { close: prev.close, side: prev.side };
    }

    const closeRange = adaptiveState.closeRange[idx];
    updateAdaptiveRange(closeRange, closeMetric, 0.035);
    const closeSpan = Math.max(0.12, closeRange.max - closeRange.min);
    const closeNorm = clamp((closeMetric - closeRange.min) / closeSpan, 0, 1);
    const rawClose = closeMin + closeNorm * (closeMax - closeMin);

    const sideBaseline = adaptiveState.sideBaseline[idx];
    if (closeNorm < 0.35) {
      if (sideBaseline.count === 0) {
        sideBaseline.sum = metrics.side;
      } else {
        sideBaseline.sum = sideBaseline.sum * 0.985 + metrics.side * 0.015;
      }
      sideBaseline.count += 1;
    }
    const sideCenter = sideBaseline.count > 0 ? sideBaseline.sum : metrics.side;
    const centeredSide = metrics.side - sideCenter;

    const sideRange = adaptiveState.sideRange[idx];
    updateAdaptiveRange(sideRange, centeredSide, 0.035);
    const observedAbs = Math.max(Math.abs(sideRange.min), Math.abs(sideRange.max));
    const denom = Math.max(0.12, observedAbs);
    const sideNorm = clamp((centeredSide / denom) * sideGain, -1, 1);
    const rawSide = clamp(sideNorm * sideMaxDeg, -sideMaxDeg, sideMaxDeg);

    const smoothClose = prev.close + (rawClose - prev.close) * alpha;
    const smoothSide = prev.side + (rawSide - prev.side) * alpha;

    return {
      close: clamp(smoothClose, closeMin, closeMax),
      side: clamp(smoothSide, -sideMaxDeg, sideMaxDeg),
    };
  });
  adaptiveState.lastPalmAnchors = anchors;
  return next;
}

async function loadScript(url: string): Promise<void> {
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

export default function MediaPipeDualTeleop({
  connected,
  speed,
  openCommandDeg,
  closeCommandDeg,
  onSendHandVectorBatch,
  onSendDualHandVectorBatch,
  onSendHandMotorTargets,
  onEvent,
  onError,
}: MediaPipeDualTeleopProps): JSX.Element {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const handsRef = useRef<MediaPipeHands | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const pendingFrameRef = useRef<boolean>(false);
  const runningRef = useRef<boolean>(false);
  const sendingRef = useRef<boolean>(false);
  const pendingSendRef = useRef<boolean>(false);
  const queuedByHandRef = useRef<Partial<Record<HandName, FingerCommand[]>>>({});
  const lastSentByHandRef = useRef<Record<HandName, FingerCommand[]>>({
    left: emptyCommands(),
    right: emptyCommands(),
  });
  const smoothByHandRef = useRef<Record<HandName, FingerCommand[]>>({
    left: emptyCommands(),
    right: emptyCommands(),
  });
  const adaptiveByHandRef = useRef<Record<HandName, FingerAdaptiveState>>(makeAdaptiveStateByHand());
  const lastSentMsRef = useRef<number>(0);
  const inferencePendingRef = useRef<boolean>(false);
  const motorTargetsSendingRef = useRef<boolean>(false);
  const motorTargetsPendingRef = useRef<boolean>(false);
  const queuedTargetsByHandRef = useRef<Partial<Record<HandName, number[]>>>({});
  const lastInferenceMsRef = useRef<number>(0);
  const lastTraceRequestMsByHandRef = useRef<Record<HandName, number>>({ left: 0, right: 0 });

  const [running, setRunning] = useState<boolean>(false);
  const [driveEnabled, setDriveEnabled] = useState<boolean>(true);
  const [controlMode, setControlMode] = useState<'direct' | 'inference'>('direct');
  const [mirror, setMirror] = useState<boolean>(true);
  const [sendIntervalMs, setSendIntervalMs] = useState<number>(55);
  const [deadbandDeg, setDeadbandDeg] = useState<number>(2.4);
  const [teleopSpeed, setTeleopSpeed] = useState<number>(() => clampSpeed(speed));
  const [traceEnabled, setTraceEnabled] = useState<boolean>(false);
  const [sideMaxDeg, setSideMaxDeg] = useState<number>(120);
  const [sideGain, setSideGain] = useState<number>(2.0);
  const [smoothing, setSmoothing] = useState<number>(0.28);
  const [status, setStatus] = useState<string>('Idle');
  const [detectedText, setDetectedText] = useState<string>('none');
  const [modelsStatus, setModelsStatus] = useState<string>('Chargement des modeles IA...');
  const [modelOptions, setModelOptions] = useState<MotorModelOption[]>([]);
  const [selectedSessionByHand, setSelectedSessionByHand] = useState<Record<HandName, string>>({ left: '', right: '' });
  const [selectedModelByHand, setSelectedModelByHand] = useState<Record<HandName, string>>({ left: '', right: '' });
  const [predictedTargetsByHand, setPredictedTargetsByHand] = useState<Record<HandName, number[]>>({ left: [], right: [] });
  const [activeModelByHand, setActiveModelByHand] = useState<Record<HandName, LoadedMotorModelState | null>>({ left: null, right: null });
  const [modelLoadPendingByHand, setModelLoadPendingByHand] = useState<Record<HandName, boolean>>({ left: false, right: false });
  const [modelLoadMessageByHand, setModelLoadMessageByHand] = useState<Record<HandName, string>>({ left: '', right: '' });
  const [modelTraceByHand, setModelTraceByHand] = useState<Record<HandName, MotorInferenceTrace | null>>({ left: null, right: null });
  const [liveByHand, setLiveByHand] = useState<Record<HandName, FingerCommand[]>>({
    left: emptyCommands(),
    right: emptyCommands(),
  });

  const controlModeRef = useRef<'direct' | 'inference'>('direct');
  const selectedSessionByHandRef = useRef<Record<HandName, string>>({ left: '', right: '' });
  const selectedModelByHandRef = useRef<Record<HandName, string>>({ left: '', right: '' });
  const preloadSeqByHandRef = useRef<Record<HandName, number>>({ left: 0, right: 0 });
  const pendingTraceDebugKeyByHandRef = useRef<Record<HandName, string>>({ left: '', right: '' });
  const activeModelByHandRef = useRef<Record<HandName, LoadedMotorModelState | null>>({ left: null, right: null });
  const traceEnabledRef = useRef<boolean>(false);
  const processResultsRef = useRef<(results: MediaPipeResults) => void>(() => {});

  const settingsRef = useRef({
    driveEnabled,
    sendIntervalMs,
    deadbandDeg,
    openCommandDeg,
    closeCommandDeg,
    sideMaxDeg,
    sideGain,
    smoothing,
    speed: teleopSpeed,
  });

  useEffect(() => {
    settingsRef.current = {
      driveEnabled,
      sendIntervalMs,
      deadbandDeg,
      openCommandDeg,
      closeCommandDeg,
      sideMaxDeg,
      sideGain,
      smoothing,
      speed: teleopSpeed,
    };
  }, [driveEnabled, sendIntervalMs, deadbandDeg, openCommandDeg, closeCommandDeg, sideMaxDeg, sideGain, smoothing, teleopSpeed]);

  useEffect(() => {
    setTeleopSpeed(clampSpeed(speed));
  }, [speed]);

  useEffect(() => {
    controlModeRef.current = controlMode;
  }, [controlMode]);

  useEffect(() => {
    if (traceEnabled) {
      lastTraceRequestMsByHandRef.current = { left: 0, right: 0 };
    } else {
      lastTraceRequestMsByHandRef.current = { left: 0, right: 0 };
      setModelTraceByHand({ left: null, right: null });
    }
    traceEnabledRef.current = traceEnabled;
  }, [traceEnabled]);

  const logMotorDebug = useCallback((event: string, payload?: Record<string, unknown>, level = 'INFO') => {
    void apiPost('/api/debug/frontend-log', {
      level,
      event,
      payload: {
        ...(payload ?? {}),
        ts: Date.now(),
      },
    }).catch(() => {
      // Never block dual teleop on debug log transport errors.
    });
  }, []);

  useEffect(() => {
    selectedSessionByHandRef.current = selectedSessionByHand;
    selectedModelByHandRef.current = selectedModelByHand;
  }, [selectedModelByHand, selectedSessionByHand]);

  useEffect(() => {
    activeModelByHandRef.current = activeModelByHand;
  }, [activeModelByHand]);

  useEffect(() => {
    lastInferenceMsRef.current = 0;
    lastTraceRequestMsByHandRef.current = { left: 0, right: 0 };
  }, [controlMode, selectedSessionByHand, selectedModelByHand, traceEnabled]);

  useEffect(() => {
    pendingSendRef.current = false;
    queuedByHandRef.current = {};
    inferencePendingRef.current = false;
    motorTargetsPendingRef.current = false;
    motorTargetsSendingRef.current = false;
    queuedTargetsByHandRef.current = {};
    if (controlMode === 'inference') {
      setStatus((current) => (
        current.startsWith('Inference error:')
          ? current
          : 'Inference IA dual active. Aucun mapping direct ne sera envoye.'
      ));
    } else {
      setModelTraceByHand({ left: null, right: null });
    }
  }, [controlMode]);

  const loadMotorModels = useCallback(async () => {
    const response = await apiGet<MotorModelListPayload>('/api/ml/motor-models');
    const nextOptions = normalizeMotorModelOptions(response, 'left');
    setModelOptions(nextOptions);
    if (nextOptions.length === 0) {
      setModelsStatus('Aucun modele IA sauvegarde.');
      setSelectedSessionByHand({ left: '', right: '' });
      setSelectedModelByHand({ left: '', right: '' });
      setActiveModelByHand({ left: null, right: null });
      setModelTraceByHand({ left: null, right: null });
      setModelLoadMessageByHand({ left: '', right: '' });
      return;
    }
    setModelsStatus('Modeles IA charges. Priorite a la meme main, remap cross-hand autorise.');
    setSelectedSessionByHand((prev) => {
      const next = { ...prev };
      (['left', 'right'] as HandName[]).forEach((robotHand) => {
        const currentModelName = selectedModelByHandRef.current[robotHand];
        const currentExists = nextOptions.some(
          (option) => option.sessionId === prev[robotHand] && option.modelName === currentModelName
        );
        if (currentExists) {
          return;
        }
        const preferred = nextOptions.find((option) => option.hand === robotHand && option.selected)
          ?? nextOptions.find((option) => option.hand === robotHand)
          ?? nextOptions.find((option) => option.selected)
          ?? nextOptions[0];
        next[robotHand] = preferred?.sessionId || '';
      });
      return next;
    });
    setSelectedModelByHand((prev) => {
      const next = { ...prev };
      (['left', 'right'] as HandName[]).forEach((robotHand) => {
        const currentSessionId = selectedSessionByHandRef.current[robotHand];
        const currentExists = nextOptions.some(
          (option) => option.sessionId === currentSessionId && option.modelName === prev[robotHand]
        );
        if (currentExists) {
          return;
        }
        const preferred = nextOptions.find((option) => option.hand === robotHand && option.selected)
          ?? nextOptions.find((option) => option.hand === robotHand)
          ?? nextOptions.find((option) => option.selected)
          ?? nextOptions[0];
        next[robotHand] = preferred?.modelName || '';
      });
      return next;
    });
  }, []);

  const preloadSelectedModel = useCallback(async (robotHand: HandName, sessionId: string, modelName: string) => {
    const requestSeq = preloadSeqByHandRef.current[robotHand] + 1;
    const selectionKey = `${robotHand}:${sessionId}:${modelName}`;
    preloadSeqByHandRef.current = { ...preloadSeqByHandRef.current, [robotHand]: requestSeq };
    setModelLoadPendingByHand((prev) => ({ ...prev, [robotHand]: true }));
    setModelLoadMessageByHand((prev) => ({ ...prev, [robotHand]: 'Chargement du modele actif...' }));
    logMotorDebug('dual_motor_model_selection_requested', {
      hand: robotHand,
      session_id: sessionId,
      model_name: modelName,
    });
    try {
      const response = await apiPost<MotorModelLoadResponse>('/api/ml/motor-models/load', {
        hand: robotHand,
        session_id: sessionId,
        model_name: modelName,
      });
      if (preloadSeqByHandRef.current[robotHand] !== requestSeq) {
        return;
      }
      setActiveModelByHand((prev) => ({
        ...prev,
        [robotHand]: {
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
        },
      }));
      setModelLoadPendingByHand((prev) => ({ ...prev, [robotHand]: false }));
      setModelLoadMessageByHand((prev) => ({
        ...prev,
        [robotHand]: '',
      }));
      pendingTraceDebugKeyByHandRef.current = {
        ...pendingTraceDebugKeyByHandRef.current,
        [robotHand]: selectionKey,
      };
      logMotorDebug('dual_motor_model_selection_loaded', {
        hand: robotHand,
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
      if (preloadSeqByHandRef.current[robotHand] !== requestSeq) {
        return;
      }
      const message = error instanceof Error ? error.message : String(error);
      setModelLoadPendingByHand((prev) => ({ ...prev, [robotHand]: false }));
      setModelLoadMessageByHand((prev) => ({ ...prev, [robotHand]: `Erreur chargement modele: ${message}` }));
      setActiveModelByHand((prev) => ({ ...prev, [robotHand]: null }));
      setModelTraceByHand((prev) => ({ ...prev, [robotHand]: null }));
      logMotorDebug('dual_motor_model_selection_failed', {
        hand: robotHand,
        session_id: sessionId,
        model_name: modelName,
        error: message,
      }, 'ERROR');
    }
  }, [logMotorDebug]);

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
    (['left', 'right'] as HandName[]).forEach((robotHand) => {
      const sessionId = selectedSessionByHand[robotHand];
      const modelName = selectedModelByHand[robotHand];
      if (!sessionId || !modelName) {
        setModelLoadPendingByHand((prev) => ({ ...prev, [robotHand]: false }));
        setActiveModelByHand((prev) => ({ ...prev, [robotHand]: null }));
        setModelTraceByHand((prev) => ({ ...prev, [robotHand]: null }));
        setModelLoadMessageByHand((prev) => ({ ...prev, [robotHand]: '' }));
        pendingTraceDebugKeyByHandRef.current = {
          ...pendingTraceDebugKeyByHandRef.current,
          [robotHand]: '',
        };
        return;
      }
      void preloadSelectedModel(robotHand, sessionId, modelName);
    });
  }, [preloadSelectedModel, selectedModelByHand, selectedSessionByHand]);

  const sessionGroupsByHand = useMemo(
    () => ({
      left: buildMotorModelSessionGroups(modelOptions, 'left'),
      right: buildMotorModelSessionGroups(modelOptions, 'right'),
    }),
    [modelOptions]
  );

  const selectedModelOptionByHand = useMemo(() => ({
    left: modelOptions.find(
      (option) => option.sessionId === selectedSessionByHand.left && option.modelName === selectedModelByHand.left
    ) ?? null,
    right: modelOptions.find(
      (option) => option.sessionId === selectedSessionByHand.right && option.modelName === selectedModelByHand.right
    ) ?? null,
  }), [modelOptions, selectedModelByHand.left, selectedModelByHand.right, selectedSessionByHand.left, selectedSessionByHand.right]);

  const drawPreview = useCallback((allLandmarks: Landmark[][], labels: CameraHand[]) => {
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
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    if (mirror) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, width, height);

    const FINGER_TIP_IDS = [8, 12, 16, 4];
    const FINGER_NAMES = ['Idx', 'Mid', 'Rng', 'Thb'];
    const BAR_W = 28;
    const BAR_H = 5;

    for (let i = 0; i < allLandmarks.length; i += 1) {
      const landmarks = allLandmarks[i];
      const label = labels[i] ?? 'unknown';
      const stroke = label === 'left' ? 'rgba(59,130,246,0.9)' : label === 'right' ? 'rgba(244,63,94,0.9)' : 'rgba(16,185,129,0.9)';
      const fill = label === 'left' ? 'rgba(96,165,250,0.95)' : label === 'right' ? 'rgba(251,113,133,0.95)' : 'rgba(34,197,94,0.95)';

      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.4;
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

      ctx.fillStyle = fill;
      for (const p of landmarks) {
        ctx.beginPath();
        ctx.arc(p.x * width, p.y * height, 2.6, 0, Math.PI * 2);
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
          ctx.fillStyle = fill;
          ctx.font = 'bold 12px sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText(
            label === 'left' ? 'LEFT' : label === 'right' ? 'RIGHT' : '?',
            wrist.x * width,
            wrist.y * height + 18
          );
        }
      }
    }

    ctx.restore();
  }, [mirror]);

  const flushQueued = useCallback(() => {
    if (sendingRef.current) {
      return;
    }
    sendingRef.current = true;

    void (async () => {
      try {
        while (pendingSendRef.current) {
          pendingSendRef.current = false;
          const snapshot = queuedByHandRef.current;
          queuedByHandRef.current = {};

          const entries: Array<[HandName, FingerCommand[]]> = [];
          if (snapshot.left) {
            entries.push(['left', snapshot.left]);
          }
          if (snapshot.right) {
            entries.push(['right', snapshot.right]);
          }

          const leftVectors = snapshot.left?.map((v) => ({ close: v.close, side: v.side })) ?? null;
          const rightVectors = snapshot.right?.map((v) => ({ close: v.close, side: v.side })) ?? null;

          if (leftVectors && rightVectors && onSendDualHandVectorBatch) {
            await onSendDualHandVectorBatch(leftVectors, rightVectors, settingsRef.current.speed);
            lastSentByHandRef.current.left = leftVectors.map((v) => ({ close: v.close, side: v.side }));
            lastSentByHandRef.current.right = rightVectors.map((v) => ({ close: v.close, side: v.side }));
            continue;
          }

          await Promise.all(
            entries.map(async ([hand, vectors]) => {
              await onSendHandVectorBatch(
                hand,
                vectors.map((v) => ({ close: v.close, side: v.side })),
                settingsRef.current.speed
              );
              lastSentByHandRef.current[hand] = vectors.map((v) => ({ close: v.close, side: v.side }));
            })
          );
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setStatus(`Send error: ${message}`);
        onError?.(message);
      } finally {
        sendingRef.current = false;
      }
    })();
  }, [onError, onSendDualHandVectorBatch, onSendHandVectorBatch]);

  const flushQueuedMotorTargets = useCallback(() => {
    if (motorTargetsSendingRef.current || !onSendHandMotorTargets) {
      return;
    }
    motorTargetsSendingRef.current = true;
    void (async () => {
      try {
        while (motorTargetsPendingRef.current) {
          motorTargetsPendingRef.current = false;
          const snapshot = { ...queuedTargetsByHandRef.current };
          const tasks: Promise<void>[] = [];
          (['left', 'right'] as HandName[]).forEach((hand) => {
            const targets = snapshot[hand]?.slice(0, 8) ?? [];
            if (targets.length !== 8) {
              return;
            }
            if (settingsRef.current.driveEnabled && connected) {
              tasks.push(onSendHandMotorTargets(hand, targets, settingsRef.current.speed));
            }
          });
          if (tasks.length > 0) {
            await Promise.all(tasks);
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

  const runBatchInference = useCallback(
    async (items: Array<{ hand: HandName; sessionId: string; modelName: string; features: number[] }>) => {
      if (items.length === 0) {
        return;
      }
      const now = Date.now();
      const includeTraceByHand: Record<HandName, boolean> = { left: false, right: false };
      (['left', 'right'] as HandName[]).forEach((hand) => {
        const activeModel = activeModelByHandRef.current[hand];
        const canTraceModel = Boolean(
          traceEnabledRef.current
          && activeModel
          && (activeModel.modelKind === 'mlp' || activeModel.modelKind === 'mlp_v2')
        );
        if (!canTraceModel) {
          includeTraceByHand[hand] = false;
          return;
        }
        const allowed = now - lastTraceRequestMsByHandRef.current[hand] >= TRACE_REFRESH_INTERVAL_MS;
        includeTraceByHand[hand] = allowed;
        if (allowed) {
          lastTraceRequestMsByHandRef.current = {
            ...lastTraceRequestMsByHandRef.current,
            [hand]: now,
          };
        }
      });
      items.forEach((item) => {
        const requestKey = `${item.hand}:${item.sessionId}:${item.modelName}`;
        if (pendingTraceDebugKeyByHandRef.current[item.hand] === requestKey) {
          logMotorDebug('dual_motor_inference_dispatch', {
            hand: item.hand,
            session_id: item.sessionId,
            model_name: item.modelName,
            include_trace: includeTraceByHand[item.hand],
            feature_count: item.features.length,
          });
        }
      });
      const response = await apiPost<{
        ok: boolean;
        items: Array<{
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
        }>;
      }>('/api/ml/motor-infer-batch', {
        items: items.map((item) => ({
          hand: item.hand,
          session_id: item.sessionId,
          model_name: item.modelName,
          features: item.features,
          include_trace: includeTraceByHand[item.hand],
        })),
      });
      const nextPredictions: Record<HandName, number[]> = { left: [], right: [] };
      const nextTraces: Partial<Record<HandName, MotorInferenceTrace | null>> = {};
      (response.items || []).forEach((item) => {
        const itemHand: HandName | '' = item.hand === 'left' || item.hand === 'right' ? item.hand : '';
        if (!itemHand) {
          return;
        }
        const requestedItem = items.find((candidate) => candidate.hand === itemHand);
        if (requestedItem && (item.session_id !== requestedItem.sessionId || item.model_name !== requestedItem.modelName)) {
          logMotorDebug('dual_motor_inference_selection_mismatch', {
            hand: itemHand,
            requested_session_id: requestedItem.sessionId,
            requested_model_name: requestedItem.modelName,
            actual_session_id: item.session_id,
            actual_model_name: item.model_name,
            actual_artifact_path: item.artifact_path,
          }, 'WARN');
        }
        const targets = Array.isArray(item.motor_targets_deg)
          ? item.motor_targets_deg.map((value) => Number(value)).filter((value) => Number.isFinite(value))
          : [];
        if (targets.length === 8) {
          nextPredictions[itemHand] = targets;
        }
        if (item.trace && (item.model_kind === 'mlp' || item.model_kind === 'mlp_v2')) {
          nextTraces[itemHand] = item.trace;
        } else if (!traceEnabledRef.current) {
          nextTraces[itemHand] = null;
        }
        setActiveModelByHand((prev) => {
          const current = prev[itemHand];
          if (!current) {
            return prev;
          }
          return {
            ...prev,
            [itemHand]: {
              ...current,
              sourceHand: item.source_hand,
              crossHandRemap: Boolean(item.cross_hand_remap),
              featureSpaceRemap: Boolean(item.feature_space_remap),
              artifactPath: item.artifact_path,
              resolvedArtifactPath: item.resolved_artifact_path,
              cacheHit: Boolean(item.cache_hit),
              modelKind: item.model_kind,
              featureCount: Number(item.feature_count || current.featureCount || 0),
              loadedAtMs: Date.now(),
            },
          };
        });
        const requestKey = `${itemHand}:${requestedItem?.sessionId || ''}:${requestedItem?.modelName || ''}`;
        if (pendingTraceDebugKeyByHandRef.current[itemHand] === requestKey) {
          logMotorDebug('dual_motor_inference_result', {
            hand: itemHand,
            requested_session_id: requestedItem?.sessionId || '',
            requested_model_name: requestedItem?.modelName || '',
            actual_session_id: item.session_id,
            actual_model_name: item.model_name,
            source_hand: item.source_hand,
            target_hand: item.hand,
            cross_hand_remap: item.cross_hand_remap,
            feature_space_remap: item.feature_space_remap,
            model_kind: item.model_kind,
            artifact_path: item.artifact_path,
            resolved_artifact_path: item.resolved_artifact_path,
            target_preview: targets.slice(0, 4),
          });
          pendingTraceDebugKeyByHandRef.current = {
            ...pendingTraceDebugKeyByHandRef.current,
            [itemHand]: '',
          };
        }
      });
      if (Object.keys(nextTraces).length > 0 || !traceEnabledRef.current) {
        setModelTraceByHand((prev) => ({
          left: Object.prototype.hasOwnProperty.call(nextTraces, 'left') ? (nextTraces.left ?? null) : prev.left,
          right: Object.prototype.hasOwnProperty.call(nextTraces, 'right') ? (nextTraces.right ?? null) : prev.right,
        }));
      }
      setPredictedTargetsByHand((prev) => ({
        left: nextPredictions.left.length === 8 ? nextPredictions.left : prev.left,
        right: nextPredictions.right.length === 8 ? nextPredictions.right : prev.right,
      }));
      if (onSendHandMotorTargets) {
        queuedTargetsByHandRef.current = {
          ...queuedTargetsByHandRef.current,
          ...(nextPredictions.left.length === 8 ? { left: nextPredictions.left } : {}),
          ...(nextPredictions.right.length === 8 ? { right: nextPredictions.right } : {}),
        };
        motorTargetsPendingRef.current = true;
        flushQueuedMotorTargets();
      }
    },
    [flushQueuedMotorTargets, logMotorDebug, onSendHandMotorTargets]
  );

  const processResults = useCallback((results: MediaPipeResults) => {
    const allLandmarks = Array.isArray(results.multiHandLandmarks) ? results.multiHandLandmarks : [];
    const handednessRaw = Array.isArray(results.multiHandedness) ? results.multiHandedness : [];
    const labels: CameraHand[] = handednessRaw.map((x) => mediaPipeLabelToUserHand(parseCameraHandLabel(x)));

    drawPreview(allLandmarks, labels);
    if (allLandmarks.length === 0) {
      setDetectedText('none');
      return;
    }

    const detectedLabels = labels.map((x) => (x === 'unknown' ? 'unknown' : x)).join(', ');
    setDetectedText(detectedLabels);

    const nextByRobotHand: Partial<Record<HandName, FingerCommand[]>> = {};
    const featuresByRobotHand: Partial<Record<HandName, number[]>> = {};
    for (let i = 0; i < allLandmarks.length; i += 1) {
      const userHand = labels[i] ?? 'unknown';
      const robotHand = userToRobotHand(userHand);
      if (!robotHand) {
        continue;
      }

      const prev = smoothByHandRef.current[robotHand] ?? emptyCommands();
      const adaptive = adaptiveByHandRef.current[robotHand] ?? makeFingerAdaptiveState();
      const commands = computeFingerCommands(
        allLandmarks[i],
        robotHand,
        prev,
        adaptive,
        {
          openCommandDeg: settingsRef.current.openCommandDeg,
          closeCommandDeg: settingsRef.current.closeCommandDeg,
          sideMaxDeg: settingsRef.current.sideMaxDeg,
          sideGain: settingsRef.current.sideGain,
          smoothing: settingsRef.current.smoothing,
        }
      );
      smoothByHandRef.current[robotHand] = commands;
      nextByRobotHand[robotHand] = commands;
      const poseFeatures = extractPoseFeatures(allLandmarks[i] as Array<{ x: number; y: number; z?: number }>);
      if (Array.isArray(poseFeatures) && poseFeatures.length > 0) {
        featuresByRobotHand[robotHand] = poseFeatures;
      }
    }

    setLiveByHand({
      left: nextByRobotHand.left ?? smoothByHandRef.current.left,
      right: nextByRobotHand.right ?? smoothByHandRef.current.right,
    });

    const now = performance.now();
    if (controlModeRef.current === 'inference') {
      const batchItems: Array<{ hand: HandName; sessionId: string; modelName: string; features: number[] }> = [];
      (['left', 'right'] as HandName[]).forEach((hand) => {
        const sessionId = selectedSessionByHandRef.current[hand];
        const modelName = selectedModelByHandRef.current[hand];
        const features = featuresByRobotHand[hand];
        if (!sessionId || !modelName || !features || features.length === 0) {
          return;
        }
        batchItems.push({ hand, sessionId, modelName, features });
      });
      if (batchItems.length === 0) {
        setStatus('Choisis un modele IA pour chaque main a piloter.');
        return;
      }
      if (now - lastInferenceMsRef.current < settingsRef.current.sendIntervalMs || inferencePendingRef.current) {
        return;
      }
      inferencePendingRef.current = true;
      lastInferenceMsRef.current = now;
      void runBatchInference(batchItems).catch((err) => {
        const message = err instanceof Error ? err.message : String(err);
        setStatus(`Inference error: ${message}`);
        onError?.(message);
      }).finally(() => {
        inferencePendingRef.current = false;
      });
      return;
    }

    if (!settingsRef.current.driveEnabled || !connected) {
      return;
    }
    if (now - lastSentMsRef.current < settingsRef.current.sendIntervalMs) {
      return;
    }

    let changed = false;
    (['left', 'right'] as HandName[]).forEach((hand) => {
      const next = nextByRobotHand[hand];
      if (!next) {
        return;
      }
      const prev = lastSentByHandRef.current[hand] ?? emptyCommands();
      for (let i = 0; i < 4; i += 1) {
        const dClose = Math.abs((next[i]?.close ?? 0) - (prev[i]?.close ?? 0));
        const dSide = Math.abs((next[i]?.side ?? 0) - (prev[i]?.side ?? 0));
        if (dClose > settingsRef.current.deadbandDeg || dSide > settingsRef.current.deadbandDeg) {
          changed = true;
          break;
        }
      }
    });
    if (!changed) {
      return;
    }

    queuedByHandRef.current = {
      ...queuedByHandRef.current,
      ...nextByRobotHand,
    };
    pendingSendRef.current = true;
    lastSentMsRef.current = now;
    flushQueued();
  }, [connected, drawPreview, flushQueued, onError, runBatchInference]);

  useEffect(() => {
    processResultsRef.current = processResults;
  }, [processResults]);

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
        // Ignore close failures.
      }
    }

    pendingFrameRef.current = false;
    pendingSendRef.current = false;
    sendingRef.current = false;
    inferencePendingRef.current = false;
    motorTargetsPendingRef.current = false;
    motorTargetsSendingRef.current = false;
    queuedByHandRef.current = {};
    queuedTargetsByHandRef.current = {};
    smoothByHandRef.current = {
      left: emptyCommands(),
      right: emptyCommands(),
    };
    lastSentByHandRef.current = {
      left: emptyCommands(),
      right: emptyCommands(),
    };
    adaptiveByHandRef.current = makeAdaptiveStateByHand();
    setLiveByHand({
      left: emptyCommands(),
      right: emptyCommands(),
    });
    setDetectedText('none');
    setPredictedTargetsByHand({ left: [], right: [] });
    setModelTraceByHand({ left: null, right: null });
    setStatus('Stopped');
  }, []);

  const startTeleop = useCallback(async () => {
    if (runningRef.current) {
      return;
    }
    if (!connected) {
      const msg = 'Connect controller before starting dual MediaPipe.';
      setStatus(msg);
      onError?.(msg);
      return;
    }

    try {
      adaptiveByHandRef.current = makeAdaptiveStateByHand();
      smoothByHandRef.current = {
        left: emptyCommands(),
        right: emptyCommands(),
      };
      lastSentByHandRef.current = {
        left: emptyCommands(),
        right: emptyCommands(),
      };
      queuedByHandRef.current = {};
      setLiveByHand({
        left: emptyCommands(),
        right: emptyCommands(),
      });
      setDetectedText('none');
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
        maxNumHands: 2,
        modelComplexity: 1,
        minDetectionConfidence: 0.6,
        minTrackingConfidence: 0.55,
      });
      hands.onResults((results: MediaPipeResults) => {
        try {
          processResultsRef.current(results);
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          setStatus(`Tracking error: ${message}`);
        }
      });
      handsRef.current = hands;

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
      setStatus('Tracking 2 hands...');
      onEvent?.('Dual MediaPipe started');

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
  }, [connected, onError, onEvent, stopTeleop]);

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
    return driveEnabled ? 'ok' : 'neutral';
  }, [driveEnabled, running]);

  return (
    <div className="teleop-panel">
      <div className="teleop-head">
        <div>
          <h3>MediaPipe Teleop (Dual)</h3>
          <p>{controlMode === 'direct'
            ? 'Deux mains detectees: mapping direct gauche -> robot left, droite -> robot right.'
            : 'Deux mains detectees: chaque main envoie ses features au modele IA selectionne pour predire directement les targets moteurs.'}
          </p>
        </div>
        <span className={`pill ${statusClass}`}>{status}</span>
      </div>

      <div className="teleop-calib-box">
        <div className="teleop-calib-head">
          <strong>Control mode</strong>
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
            <div className="teleop-model-grid">
              {(['left', 'right'] as HandName[]).map((robotHand) => (
                <div key={`dual-model-${robotHand}`} className="teleop-model-status-card">
                  <label className="teleop-model-picker">
                    <span className="teleop-model-picker-head">
                      <strong>{`Modele IA ${robotHand}`}</strong>
                      <span>{selectedModelOptionByHand[robotHand]?.modelLabel || activeModelByHand[robotHand]?.modelLabel || 'Selection manuelle'}</span>
                    </span>
                    <div className="teleop-model-select-wrap">
                      <select
                        className="teleop-model-select"
                        value={selectedSessionByHand[robotHand] && selectedModelByHand[robotHand] ? `${selectedSessionByHand[robotHand]}::${selectedModelByHand[robotHand]}` : ''}
                        onChange={(event) => {
                          const [sessionId, modelName] = String(event.target.value || '').split('::');
                          setSelectedSessionByHand((prev) => ({ ...prev, [robotHand]: sessionId || '' }));
                          setSelectedModelByHand((prev) => ({ ...prev, [robotHand]: modelName || '' }));
                          setModelLoadMessageByHand((prev) => ({ ...prev, [robotHand]: '' }));
                          setModelTraceByHand((prev) => ({ ...prev, [robotHand]: null }));
                          logMotorDebug('dual_motor_model_selection_changed', {
                            hand: robotHand,
                            session_id: sessionId || '',
                            model_name: modelName || '',
                          });
                        }}
                      >
                        <option value="">Choisir un modele</option>
                        {sessionGroupsByHand[robotHand].map((session) => (
                          <optgroup
                            key={`${robotHand}-${session.sessionId}`}
                            label={`${session.isBestSession ? '👑 ' : ''}${new Date(session.createdAt).toLocaleString('fr-FR')} · ${session.sampleCount} samples · best val ${session.bestValidationMae?.toFixed(2) ?? 'n/a'}`}
                          >
                            {session.models.map((option) => (
                              <option key={`${robotHand}-${option.sessionId}-${option.modelName}`} value={`${option.sessionId}::${option.modelName}`}>
                                {`${option.hand.toUpperCase()} · Top ${option.rank} · ${option.modelLabel} · val ${option.validationMae?.toFixed(2) ?? 'n/a'} · test ${option.testMae?.toFixed(2) ?? 'n/a'}`}
                              </option>
                            ))}
                          </optgroup>
                        ))}
                      </select>
                    </div>
                  </label>
                  {modelLoadPendingByHand[robotHand] && (
                    <div className="esp32-loader-row">
                      <span className="setup-spinner" />
                      <span className="inline-note">Chargement du modele selectionne...</span>
                    </div>
                  )}
                  {modelLoadMessageByHand[robotHand] && (
                    <div className="inline-note">{modelLoadMessageByHand[robotHand]}</div>
                  )}
                </div>
              ))}
            </div>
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
          Drive both hands
        </label>

        <label className="checkbox-row">
          <input type="checkbox" checked={mirror} onChange={(e) => setMirror(e.target.checked)} />
          Mirror preview
        </label>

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

        <div className="teleop-inline-control">
          <label>
            Send threshold (deg)
            <input
              type="number"
              min={0.5}
              max={12}
              step={0.1}
              value={deadbandDeg}
              onChange={(e) => setDeadbandDeg(clamp(Number(e.target.value) || 2.4, 0.5, 12))}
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
      </div>

      <div className="teleop-stage">
        <div className="teleop-visual-stack">
          <div className="teleop-video-wrap">
            <video ref={videoRef} playsInline muted className="teleop-video-hidden" />
            <canvas ref={canvasRef} width={640} height={360} className="teleop-canvas" />
          </div>
          {controlMode === 'inference' && traceEnabled && (
            <div className="teleop-trace-dual-grid">
              {(['left', 'right'] as HandName[]).map((hand) => (
                <MotorInferenceTracePanel
                  key={`trace-${hand}`}
                  title={`Trace ${hand}`}
                  trace={modelTraceByHand[hand]}
                  predictedTargets={predictedTargetsByHand[hand]}
                  emptyLabel={
                    activeModelByHand[hand] && activeModelByHand[hand]?.modelKind !== 'mlp' && activeModelByHand[hand]?.modelKind !== 'mlp_v2'
                      ? `Visualisation detaillee reservee aux modeles MLP. Modele actif: ${activeModelByHand[hand]?.modelKind}.`
                      : `La trace MLP apparaitra ici pour la main ${hand} des qu une prediction IA sera calculee.`
                  }
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export type { FingerCommand };
