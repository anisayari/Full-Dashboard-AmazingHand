import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import { apiGet, apiPost, type HandName } from './api';
import {
  extractPoseFeatures,
  type NormalizedFingerCommand,
  type PoseSample,
} from './handPoseModel';
import { computePalmFrame, type MappingLandmark } from './mediapipeMapping';

interface AIHandTrainingPanelProps {
  defaultHand?: HandName;
  connected?: boolean;
  onResolvePoseTargets?: (hand: HandName, outputs: NormalizedFingerCommand[]) => PoseTargetResolution | null;
  onPreviewPose?: (hand: HandName, outputs: NormalizedFingerCommand[]) => Promise<void>;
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
type CameraHand = HandName | 'unknown';
type FingerIndex = 0 | 1 | 2 | 3;

declare global {
  interface Window {
    Hands?: MediaPipeHandsCtor;
  }
}

interface OrientationMeta {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  palmScale: number;
  centerX: number;
  centerY: number;
  centerZ: number;
}

interface NormalizedPoint {
  x: number;
  y: number;
  z: number;
}

interface TrainingStep {
  id: string;
  title: string;
  hint: string;
  motionHint: string;
  outputs: NormalizedFingerCommand[];
}

interface FingerVectorDeg {
  close: number;
  side: number;
}

interface PoseTargetResolution {
  vectorTargetsDeg: FingerVectorDeg[];
  motorTargetsDeg: number[];
  motorIds?: number[];
}

interface TrainingSampleRecord extends PoseSample {
  sampleId: string;
  hand: HandName;
  stepId: string;
  stepTitle: string;
  capturedAt: string;
  sampleIndex: number;
  normalizedLandmarks: NormalizedPoint[];
  orientation: OrientationMeta;
  vectorTargetsDeg: FingerVectorDeg[];
  motorTargetsDeg: number[];
}

interface BufferedCaptureFrame {
  features: number[];
  orientation: OrientationMeta;
}

interface TrainingCurvePoint {
  epoch: number;
  label?: string | null;
  loss: number | null;
  valLoss: number | null;
  trainMae: number | null;
  valMae: number | null;
  trainRmse: number | null;
  valRmse: number | null;
}

type TrainingCurveMetricKey = 'loss' | 'valLoss' | 'trainMae' | 'valMae' | 'trainRmse' | 'valRmse';

interface TrainingAugmentationSummary {
  baseSamples: number;
  augmentedSamples: number;
  copiesPerSample: number;
  noiseStdMin: number;
  noiseStdMax: number;
  globalScaleStd: number;
  globalShiftStdXy: number;
  globalShiftStdZ: number;
  landmarkDropoutProb: number;
  sampleMultiplier?: number;
  meanSeparationDelta?: number;
  meanSpreadRatio?: number;
}

interface TrainingMetricStats {
  mean: number;
  std: number;
  min: number;
  max: number;
}

interface TrainingEdaRiskRow {
  stepId: string;
  count: number;
  withinSpread: number;
  nearestStepId: string;
  nearestDistance: number;
  separationScore: number;
  nearestNeighborAccuracy: number;
}

interface TrainingEdaPcaPoint {
  stepId: string;
  kind: 'base' | 'aug';
  x: number;
  y: number;
}

interface TrainingEdaSnapshot {
  sampleCount: number;
  poseCount: number;
  nearestNeighborPoseAccuracy: number;
  meanWithinSpread: number;
  meanNearestDistance: number;
  meanSeparationScore: number;
  medianSeparationScore: number;
  topOverlapRisks: TrainingEdaRiskRow[];
  pca: {
    explainedVarianceRatio: [number, number];
    points: TrainingEdaPcaPoint[];
  };
}

interface TrainingEdaSummary {
  before: TrainingEdaSnapshot | null;
  after: TrainingEdaSnapshot | null;
  augmentationPreview: TrainingAugmentationSummary | null;
}

interface TrainingModelSummary {
  modelName: string;
  label: string;
  status: string;
  phase?: string | null;
  message?: string | null;
  artifactPath: string;
  trainMae: number | null;
  valMae: number | null;
  trainRmse: number | null;
  valRmse: number | null;
  testMae: number | null;
  testRmse: number | null;
  epochs: number;
  bestIteration: number | null;
  error: string | null;
  history: TrainingCurvePoint[];
  finalHistory: TrainingCurvePoint[];
  cvFoldCount: number;
  cvRepeatCount: number;
  cvRunCount?: number;
  cvRunsCompleted?: number;
  progressEpoch?: number;
  progressTotalEpochs?: number;
  augmentation: TrainingAugmentationSummary | null;
  cvTrainMae: TrainingMetricStats | null;
  cvValMae: TrainingMetricStats | null;
  cvTrainRmse: TrainingMetricStats | null;
  cvValRmse: TrainingMetricStats | null;
  foldRuns: Array<{
    repeatIndex: number;
    repeatCount: number;
    foldIndex: number;
    foldCount: number;
    trainSampleCount: number;
    valSampleCount: number;
    trainMae: number;
    valMae: number;
    trainRmse: number;
    valRmse: number;
    bestIteration: number;
  }>;
}

interface TrainingRunSummary {
  modelName: string;
  modelLabel: string;
  trainMae: number;
  valMae: number | null;
  trainRmse: number | null;
  valRmse: number | null;
  testMae: number | null;
  testRmse: number | null;
  epochs: number;
  artifactPath: string;
  trainSampleCount: number;
  valSampleCount: number;
  testSampleCount: number;
  validationStrategy: string;
  cvFoldCount: number;
  cvRepeatCount: number;
  cvRunCount: number;
  augmentation: TrainingAugmentationSummary | null;
  eda: TrainingEdaSummary | null;
  candidates: TrainingModelSummary[];
}

interface TrainingSessionRecord {
  sessionId: string;
  hand: HandName;
  createdAt: string;
  sampleCount: number;
  featureCount: number;
  summary: TrainingRunSummary | null;
}

interface PoseEdaRow {
  stepId: string;
  title: string;
  count: number;
  withinSpread: number;
  nearestDistance: number;
  separationScore: number;
}

interface PoseOverlapRisk {
  leftStepId: string;
  rightStepId: string;
  leftTitle: string;
  rightTitle: string;
  centroidDistance: number;
  overlapScore: number;
}

interface MotorTrainingStatusPayload {
  ok: boolean;
  job_id: string | null;
  status: 'idle' | 'running' | 'done' | 'error';
  hand: HandName | null;
  sample_count: number;
  epoch: number;
  total_epochs: number;
  completed_models?: number;
  total_models?: number;
  history: Array<{
    epoch: number;
    label?: string | null;
    loss: number | null;
    val_loss: number | null;
    train_mae?: number | null;
    val_mae?: number | null;
    train_rmse?: number | null;
    val_rmse?: number | null;
  }>;
  message: string;
  error?: string | null;
  models?: Array<{
    model_name?: string;
    label?: string;
    status?: string;
    phase?: string | null;
    message?: string | null;
    artifact_path?: string;
    train_mae?: number | null;
    val_mae?: number | null;
    train_rmse?: number | null;
    val_rmse?: number | null;
    test_mae?: number | null;
    test_rmse?: number | null;
    epochs?: number;
    epoch?: number;
    total_epochs?: number;
    best_iteration?: number | null;
    cv_fold_count?: number;
    cv_repeat_count?: number;
    cv_run_count?: number;
    cv_runs_completed?: number;
    augmentation?: {
      base_samples?: number;
      augmented_samples?: number;
      copies_per_sample?: number;
      noise_std_min?: number;
      noise_std_max?: number;
      global_scale_std?: number;
      global_shift_std_xy?: number;
      global_shift_std_z?: number;
      landmark_dropout_prob?: number;
      sample_multiplier?: number;
      mean_separation_delta?: number;
      mean_spread_ratio?: number;
    } | null;
    cv_train_mae?: {
      mean?: number; std?: number; min?: number; max?: number;
    } | null;
    cv_val_mae?: {
      mean?: number; std?: number; min?: number; max?: number;
    } | null;
    cv_train_rmse?: {
      mean?: number; std?: number; min?: number; max?: number;
    } | null;
    cv_val_rmse?: {
      mean?: number; std?: number; min?: number; max?: number;
    } | null;
    fold_runs?: Array<{
      repeat_index?: number;
      repeat_count?: number;
      fold_index?: number;
      fold_count?: number;
      train_sample_count?: number;
      val_sample_count?: number;
      train_mae?: number;
      val_mae?: number;
      train_rmse?: number;
      val_rmse?: number;
      best_iteration?: number;
    }>;
    error?: string | null;
    history?: Array<{
      epoch: number;
      label?: string | null;
      loss: number | null;
      val_loss: number | null;
      train_mae?: number | null;
      val_mae?: number | null;
      train_rmse?: number | null;
      val_rmse?: number | null;
    }>;
    final_history?: Array<{
      epoch: number;
      label?: string | null;
      loss: number | null;
      val_loss: number | null;
      train_mae?: number | null;
      val_mae?: number | null;
      train_rmse?: number | null;
      val_rmse?: number | null;
    }>;
  }>;
  summary?: {
    model_name?: string;
    model_label?: string;
    train_mae: number;
    val_mae: number | null;
    train_rmse?: number | null;
    val_rmse?: number | null;
    test_mae?: number | null;
    test_rmse?: number | null;
    epochs: number;
    artifact_path: string;
    train_sample_count?: number;
    val_sample_count?: number;
    test_sample_count?: number;
    validation_strategy?: string;
    cv_fold_count?: number;
    cv_repeat_count?: number;
    cv_run_count?: number;
    augmentation?: {
      base_samples?: number;
      augmented_samples?: number;
      copies_per_sample?: number;
      noise_std_min?: number;
      noise_std_max?: number;
      global_scale_std?: number;
      global_shift_std_xy?: number;
      global_shift_std_z?: number;
      landmark_dropout_prob?: number;
      sample_multiplier?: number;
      mean_separation_delta?: number;
      mean_spread_ratio?: number;
    } | null;
    eda?: {
      before?: {
        sample_count?: number;
        pose_count?: number;
        nearest_neighbor_pose_accuracy?: number;
        mean_within_spread?: number;
        mean_nearest_distance?: number;
        mean_separation_score?: number;
        median_separation_score?: number;
        top_overlap_risks?: Array<{
          step_id?: string;
          count?: number;
          within_spread?: number;
          nearest_step_id?: string;
          nearest_distance?: number;
          separation_score?: number;
          nearest_neighbor_accuracy?: number;
        }>;
        pca?: {
          explained_variance_ratio?: number[];
          points?: Array<{
            step_id?: string;
            kind?: string;
            x?: number;
            y?: number;
          }>;
        };
      } | null;
      after?: {
        sample_count?: number;
        pose_count?: number;
        nearest_neighbor_pose_accuracy?: number;
        mean_within_spread?: number;
        mean_nearest_distance?: number;
        mean_separation_score?: number;
        median_separation_score?: number;
        top_overlap_risks?: Array<{
          step_id?: string;
          count?: number;
          within_spread?: number;
          nearest_step_id?: string;
          nearest_distance?: number;
          separation_score?: number;
          nearest_neighbor_accuracy?: number;
        }>;
        pca?: {
          explained_variance_ratio?: number[];
          points?: Array<{
            step_id?: string;
            kind?: string;
            x?: number;
            y?: number;
          }>;
        };
      } | null;
      augmentation_preview?: {
        base_samples?: number;
        augmented_samples?: number;
        copies_per_sample?: number;
        noise_std_min?: number;
        noise_std_max?: number;
        global_scale_std?: number;
        global_shift_std_xy?: number;
        global_shift_std_z?: number;
        landmark_dropout_prob?: number;
        sample_multiplier?: number;
        mean_separation_delta?: number;
        mean_spread_ratio?: number;
      } | null;
    } | null;
    candidates?: Array<{
      model_name?: string;
      label?: string;
      status?: string;
      phase?: string | null;
      message?: string | null;
      artifact_path?: string;
      train_mae?: number | null;
      val_mae?: number | null;
      train_rmse?: number | null;
      val_rmse?: number | null;
      test_mae?: number | null;
      test_rmse?: number | null;
      epochs?: number;
      epoch?: number;
      total_epochs?: number;
      best_iteration?: number | null;
      cv_fold_count?: number;
      cv_repeat_count?: number;
      cv_run_count?: number;
      cv_runs_completed?: number;
      augmentation?: {
        base_samples?: number;
        augmented_samples?: number;
        copies_per_sample?: number;
        noise_std_min?: number;
        noise_std_max?: number;
        global_scale_std?: number;
        global_shift_std_xy?: number;
        global_shift_std_z?: number;
        landmark_dropout_prob?: number;
        sample_multiplier?: number;
        mean_separation_delta?: number;
        mean_spread_ratio?: number;
      } | null;
      cv_train_mae?: {
        mean?: number; std?: number; min?: number; max?: number;
      } | null;
      cv_val_mae?: {
        mean?: number; std?: number; min?: number; max?: number;
      } | null;
      cv_train_rmse?: {
        mean?: number; std?: number; min?: number; max?: number;
      } | null;
      cv_val_rmse?: {
        mean?: number; std?: number; min?: number; max?: number;
      } | null;
      fold_runs?: Array<{
        repeat_index?: number;
        repeat_count?: number;
        fold_index?: number;
        fold_count?: number;
        train_sample_count?: number;
        val_sample_count?: number;
        train_mae?: number;
        val_mae?: number;
        train_rmse?: number;
        val_rmse?: number;
        best_iteration?: number;
      }>;
      error?: string | null;
      history?: Array<{
        epoch: number;
        label?: string | null;
        loss: number | null;
        val_loss: number | null;
        train_mae?: number | null;
        val_mae?: number | null;
        train_rmse?: number | null;
        val_rmse?: number | null;
      }>;
      final_history?: Array<{
        epoch: number;
        label?: string | null;
        loss: number | null;
        val_loss: number | null;
        train_mae?: number | null;
        val_mae?: number | null;
        train_rmse?: number | null;
        val_rmse?: number | null;
      }>;
    }>;
  } | null;
}

interface MotorTrainingSessionsPayload {
  ok: boolean;
  path: string;
  updated_at?: string | null;
  sessions: Array<{
    session_id?: string;
    hand?: HandName;
    created_at?: string;
    sample_count?: number;
    feature_count?: number;
    summary?: MotorTrainingStatusPayload['summary'];
  }>;
}

interface TrainingDataset {
  version: 'ai-hand-training-v1';
  createdAt: string;
  updatedAt: string;
  samples: TrainingSampleRecord[];
}

interface TrainingDatasetStoragePayload {
  ok: boolean;
  exists?: boolean;
  path: string;
  saved_at?: string | null;
  sample_count?: number;
  stale_ignored?: boolean;
  revision?: string;
  incoming_updated_at?: string | null;
  stored_updated_at?: string | null;
  dataset: Partial<TrainingDataset> | null;
}

interface MotorEdaPayload {
  ok: boolean;
  hand: HandName;
  sample_count?: number;
  feature_count?: number;
  generated_at?: string | null;
  eda?: {
    before?: {
      sample_count?: number;
      pose_count?: number;
      nearest_neighbor_pose_accuracy?: number;
      mean_within_spread?: number;
      mean_nearest_distance?: number;
      mean_separation_score?: number;
      median_separation_score?: number;
      top_overlap_risks?: Array<{
        step_id?: string;
        count?: number;
        within_spread?: number;
        nearest_step_id?: string;
        nearest_distance?: number;
        separation_score?: number;
        nearest_neighbor_accuracy?: number;
      }>;
      pca?: {
        explained_variance_ratio?: number[];
        points?: Array<{
          step_id?: string;
          kind?: string;
          x?: number;
          y?: number;
        }>;
      };
    } | null;
    after?: {
      sample_count?: number;
      pose_count?: number;
      nearest_neighbor_pose_accuracy?: number;
      mean_within_spread?: number;
      mean_nearest_distance?: number;
      mean_separation_score?: number;
      median_separation_score?: number;
      top_overlap_risks?: Array<{
        step_id?: string;
        count?: number;
        within_spread?: number;
        nearest_step_id?: string;
        nearest_distance?: number;
        separation_score?: number;
        nearest_neighbor_accuracy?: number;
      }>;
      pca?: {
        explained_variance_ratio?: number[];
        points?: Array<{
          step_id?: string;
          kind?: string;
          x?: number;
          y?: number;
        }>;
      };
    } | null;
    augmentation_preview?: {
      base_samples?: number;
      augmented_samples?: number;
      copies_per_sample?: number;
      noise_std_min?: number;
      noise_std_max?: number;
      global_scale_std?: number;
      global_shift_std_xy?: number;
      global_shift_std_z?: number;
      landmark_dropout_prob?: number;
      sample_multiplier?: number;
      mean_separation_delta?: number;
      mean_spread_ratio?: number;
    } | null;
  } | null;
}

interface DefaultPoseJsonStep {
  id: string;
  title: string;
  hint: string;
  motionHint: string;
  outputs: NormalizedFingerCommand[];
  vectorTargetsDeg: FingerVectorDeg[];
  motorIds: number[];
  motorTargetsDeg: number[];
}

interface DefaultPoseJsonBundle {
  version: 'ai-hand-training-default-poses-v1';
  generatedAt: string;
  hand: HandName;
  steps: DefaultPoseJsonStep[];
}

interface CaptureState {
  replaceExisting?: boolean;
  active: boolean;
  stepIndex: number;
  startedAt: number;
  lastSampleAt: number;
  sampleCount: number;
  autoAdvance: boolean;
  guidedRun: boolean;
  autoRepeat: boolean;
  poseRepeat: number;
  poseTargetCount: number;
}

interface StartStepCaptureOptions {
  targetStepIndex?: number;
  autoAdvance?: boolean;
  guidedRun?: boolean;
  autoRepeat?: boolean;
  replaceExisting?: boolean;
  targetPoseCount?: number;
}

const HANDS_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js';
const CAPTURE_DURATION_MS = 1000;
const CAPTURE_DURATION_SECONDS = CAPTURE_DURATION_MS / 1000;
const SAMPLE_INTERVAL_MS = 75;
const SAMPLE_TARGET = Math.ceil(CAPTURE_DURATION_MS / SAMPLE_INTERVAL_MS);
const POSE_SAMPLE_TARGET = 10;
const AUTO_POSE_GAP_MS = 0;
const GUIDED_STEP_GAP_MS = 700;
const FINGER_LABELS = ['Index', 'Middle', 'Ring', 'Thumb'] as const;
const DEFAULT_MOTION_HINT = 'Pendant la capture, garde la pose mais tourne legerement le poignet et avance/recule la main.';

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const scriptCache = new Map<string, Promise<void>>();

function emptyDataset(): TrainingDataset {
  const now = new Date().toISOString();
  return {
    version: 'ai-hand-training-v1',
    createdAt: now,
    updatedAt: now,
    samples: [],
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function round(value: number, digits = 6): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function finiteMetricOrNull(value: unknown, digits = 4): number | null {
  if (value === null || value === undefined || value === '') {
    return null;
  }
  const numeric = Number(value);
  return Number.isFinite(numeric) ? round(numeric, digits) : null;
}

function medianNumber(values: number[]): number {
  if (values.length === 0) {
    return 0;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) {
    return (sorted[middle - 1] + sorted[middle]) * 0.5;
  }
  return sorted[middle];
}

function defaultOutputs(close = 0): NormalizedFingerCommand[] {
  return [
    { close, side: 0 },
    { close, side: 0 },
    { close, side: 0 },
    { close, side: 0 },
  ];
}

function patchOutput(
  finger: FingerIndex,
  close: number,
  side = 0,
  base?: NormalizedFingerCommand[]
): NormalizedFingerCommand[] {
  const outputs = (base ?? defaultOutputs()).map((command) => ({ ...command }));
  outputs[finger] = { close: clamp(close, 0, 1), side: clamp(side, -1, 1) };
  return outputs;
}

function patchOutputs(
  patches: Array<{ finger: FingerIndex; close: number; side?: number }>,
  base?: NormalizedFingerCommand[]
): NormalizedFingerCommand[] {
  const outputs = (base ?? defaultOutputs()).map((command) => ({ ...command }));
  patches.forEach((patch) => {
    outputs[patch.finger] = {
      close: clamp(patch.close, 0, 1),
      side: clamp(patch.side ?? 0, -1, 1),
    };
  });
  return outputs;
}

function makeTrainingSteps(): TrainingStep[] {
  const steps: TrainingStep[] = [
    {
      id: 'all_open_center',
      title: 'Main totalement ouverte',
      hint: 'Ouvre completement la main, paume a plat, doigts bien tendus et separes naturellement.',
      motionHint: DEFAULT_MOTION_HINT,
      outputs: defaultOutputs(0),
    },
    {
      id: 'all_middle_center',
      title: 'Tous les doigts mi-course',
      hint: 'Ferme tous les doigts a mi-course, comme si tu tenais une petite balle invisible sans aller jusqu au poing complet.',
      motionHint: DEFAULT_MOTION_HINT,
      outputs: defaultOutputs(0.5),
    },
    {
      id: 'all_close_center',
      title: 'Main fermee - centre',
      hint: 'Ferme la main au maximum, poing compact.',
      motionHint: DEFAULT_MOTION_HINT,
      outputs: defaultOutputs(1),
    },
  ];

  (FINGER_LABELS as readonly string[]).forEach((label, index) => {
    const finger = index as FingerIndex;
    const base = defaultOutputs(0);
    steps.push(
      {
        id: `${label.toLowerCase()}_open_center`,
        title: `${label} ouvert - centre (autres ouverts)`,
        hint: `Garde ${label.toLowerCase()} ouvert, les autres doigts restent ouverts et relaches.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0, 0, base),
      },
      {
        id: `${label.toLowerCase()}_middle_center`,
        title: `${label} mi-course - centre (autres ouverts)`,
        hint: `Place ${label.toLowerCase()} a mi-course. Les autres doigts restent ouverts.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0.5, 0, base),
      },
      {
        id: `${label.toLowerCase()}_close_center`,
        title: `${label} ferme - centre (autres ouverts)`,
        hint: `Ferme seulement ${label.toLowerCase()} au maximum, sans bouger les autres doigts.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 1, 0, base),
      },
      {
        id: `${label.toLowerCase()}_open_fist_center`,
        title: `${label} ouvert seul - centre (main fermee)`,
        hint: `Pars d un poing ferme et ouvre completement seulement ${label.toLowerCase()}. Tous les autres doigts restent fermes.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0, 0, defaultOutputs(1)),
      },
      {
        id: `${label.toLowerCase()}_open_fist_left`,
        title: `${label} ouvert seul - gauche (main fermee)`,
        hint: `Pars d un poing ferme, ouvre seulement ${label.toLowerCase()} et pousse-le vers la gauche. Tous les autres doigts restent fermes.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0, -1, defaultOutputs(1)),
      },
      {
        id: `${label.toLowerCase()}_open_fist_right`,
        title: `${label} ouvert seul - droite (main fermee)`,
        hint: `Pars d un poing ferme, ouvre seulement ${label.toLowerCase()} et pousse-le vers la droite. Tous les autres doigts restent fermes.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0, 1, defaultOutputs(1)),
      },
      {
        id: `${label.toLowerCase()}_open_left`,
        title: `${label} ouvert - gauche (autres ouverts)`,
        hint: `Garde ${label.toLowerCase()} ouvert et pousse-le vers la gauche de ta paume. Les autres doigts restent ouverts.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0, -1, base),
      },
      {
        id: `${label.toLowerCase()}_open_right`,
        title: `${label} ouvert - droite (autres ouverts)`,
        hint: `Garde ${label.toLowerCase()} ouvert et pousse-le vers la droite de ta paume. Les autres doigts restent ouverts.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0, 1, base),
      },
      {
        id: `${label.toLowerCase()}_middle_left`,
        title: `${label} mi-course - gauche`,
        hint: `Place ${label.toLowerCase()} a mi-course et pousse-le vers la gauche. Les autres doigts restent ouverts.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0.5, -0.8, base),
      },
      {
        id: `${label.toLowerCase()}_middle_right`,
        title: `${label} mi-course - droite`,
        hint: `Place ${label.toLowerCase()} a mi-course et pousse-le vers la droite. Les autres doigts restent ouverts.`,
        motionHint: DEFAULT_MOTION_HINT,
        outputs: patchOutput(finger, 0.5, 0.8, base),
      }
    );
  });

  const pairSteps: Array<{ fingers: [FingerIndex, FingerIndex]; title: string; hint: string }> = [
    {
      fingers: [0, 1],
      title: 'Index + Middle ouverts - centre (main fermee)',
      hint: 'Pars d un poing ferme et ouvre seulement index et middle au centre. Ring et thumb restent fermes.',
    },
    {
      fingers: [0, 2],
      title: 'Index + Ring ouverts - centre (main fermee)',
      hint: 'Pars d un poing ferme et ouvre seulement index et ring au centre. Middle et thumb restent fermes.',
    },
    {
      fingers: [0, 3],
      title: 'Index + Thumb ouverts - centre (main fermee)',
      hint: 'Pars d un poing ferme et ouvre seulement index et thumb au centre. Middle et ring restent fermes.',
    },
    {
      fingers: [1, 2],
      title: 'Middle + Ring ouverts - centre (main fermee)',
      hint: 'Pars d un poing ferme et ouvre seulement middle et ring au centre. Index et thumb restent fermes.',
    },
    {
      fingers: [1, 3],
      title: 'Middle + Thumb ouverts - centre (main fermee)',
      hint: 'Pars d un poing ferme et ouvre seulement middle et thumb au centre. Index et ring restent fermes.',
    },
    {
      fingers: [2, 3],
      title: 'Ring + Thumb ouverts - centre (main fermee)',
      hint: 'Pars d un poing ferme et ouvre seulement ring et thumb au centre. Index et middle restent fermes.',
    },
  ];

  pairSteps.forEach((pair) => {
    const [fingerA, fingerB] = pair.fingers;
    const labelA = FINGER_LABELS[fingerA].toLowerCase();
    const labelB = FINGER_LABELS[fingerB].toLowerCase();
    steps.push({
      id: `${labelA}_${labelB}_open_fist_center`,
      title: pair.title,
      hint: pair.hint,
      motionHint: DEFAULT_MOTION_HINT,
      outputs: patchOutputs(
        [
          { finger: fingerA, close: 0, side: 0 },
          { finger: fingerB, close: 0, side: 0 },
        ],
        defaultOutputs(1)
      ),
    });
  });

  steps.push(
    {
      id: 'peace_open_fist_center',
      title: 'Peace - centre (main fermee)',
      hint: 'Pars d un poing ferme, ouvre index et middle, puis ecarte-les l un de l autre comme un signe peace. Ring et thumb restent fermes.',
      motionHint: DEFAULT_MOTION_HINT,
      outputs: patchOutputs(
        [
          { finger: 0, close: 0, side: -1 },
          { finger: 1, close: 0, side: 1 },
        ],
        defaultOutputs(1)
      ),
    },
    {
      id: 'index_thumb_middle_fist_center',
      title: 'Index + Thumb mi-course - centre (main fermee)',
      hint: 'Pars d un poing ferme et place seulement index et thumb a mi-course. Middle et ring restent fermes.',
      motionHint: DEFAULT_MOTION_HINT,
      outputs: patchOutputs(
        [
          { finger: 0, close: 0.5, side: 0 },
          { finger: 3, close: 0.5, side: 0 },
        ],
        defaultOutputs(1)
      ),
    }
  );

  return steps;
}

const TRAINING_STEPS = makeTrainingSteps();
const TRAINING_STEP_ID_SET = new Set(TRAINING_STEPS.map((step) => step.id));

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
    script.onerror = () => {
      script.remove();
      scriptCache.delete(url);
      reject(new Error(`Cannot load ${url}`));
    };
    document.head.appendChild(script);
  });

  scriptCache.set(url, promise);
  return promise;
}

function parseCameraHandLabel(raw: unknown): CameraHand {
  if (!raw) {
    return 'unknown';
  }

  if (typeof raw === 'string') {
    const label = raw.trim().toLowerCase();
    if (label.startsWith('left')) {
      return 'left';
    }
    if (label.startsWith('right')) {
      return 'right';
    }
    return 'unknown';
  }

  if (Array.isArray(raw) && raw.length > 0) {
    return parseCameraHandLabel(raw[0]);
  }

  if (typeof raw === 'object') {
    const value = raw as { label?: unknown; classification?: Array<{ label?: string }> };
    if (typeof value.label === 'string') {
      return parseCameraHandLabel(value.label);
    }
    if (Array.isArray(value.classification) && value.classification[0]?.label) {
      return parseCameraHandLabel(value.classification[0].label);
    }
  }

  return 'unknown';
}

function mediaPipeLabelToUserHand(label: CameraHand): CameraHand {
  if (label === 'left') {
    return 'right';
  }
  if (label === 'right') {
    return 'left';
  }
  return 'unknown';
}

function normalizePoints(features: number[]): NormalizedPoint[] {
  const points: NormalizedPoint[] = [];
  for (let i = 0; i < features.length; i += 3) {
    points.push({
      x: round(features[i] ?? 0),
      y: round(features[i + 1] ?? 0),
      z: round(features[i + 2] ?? 0),
    });
  }
  return points;
}

function computeOrientationMeta(frame: ReturnType<typeof computePalmFrame>): OrientationMeta | null {
  if (!frame) {
    return null;
  }

  const zDepth = Math.max(1e-6, Math.abs(frame.z.z));
  return {
    yawDeg: round((Math.atan2(frame.z.x, zDepth) * 180) / Math.PI, 3),
    pitchDeg: round((Math.atan2(-frame.z.y, zDepth) * 180) / Math.PI, 3),
    rollDeg: round((Math.atan2(frame.x.y, frame.x.x) * 180) / Math.PI, 3),
    palmScale: round(frame.scale, 6),
    centerX: round(frame.center.x, 6),
    centerY: round(frame.center.y, 6),
    centerZ: round(frame.center.z, 6),
  };
}

function normalizeDatasetPayload(raw: Partial<TrainingDataset> | null): TrainingDataset {
  if (raw?.version !== 'ai-hand-training-v1' || !Array.isArray(raw.samples)) {
    throw new Error('Format du dataset invalide.');
  }
  const timestamp = (value: string | undefined) => {
    if (value === undefined) return new Date().toISOString();
    if (typeof value !== 'string' || !Number.isFinite(Date.parse(value))) throw new Error('Date du dataset invalide.');
    return value;
  };
  const validCommand = (entry: FingerVectorDeg) =>
    entry != null && Number.isFinite(entry.close) && Number.isFinite(entry.side);

  return {
    version: raw.version,
    createdAt: timestamp(raw.createdAt),
    updatedAt: timestamp(raw.updatedAt),
    samples: raw.samples.map((sample, index) => {
      const vectors = sample?.vectorTargetsDeg ?? [];
      const targets = sample?.motorTargetsDeg ?? [];
      if (
        !sample || typeof sample.sampleId !== 'string' || !sample.sampleId.trim()
        || !['left', 'right'].includes(sample.hand)
        || typeof sample.stepId !== 'string' || !sample.stepId.trim()
        || !Array.isArray(sample.features) || !sample.features.length || !sample.features.every(Number.isFinite)
        || !Array.isArray(sample.outputs) || !sample.outputs.every(validCommand)
        || !Array.isArray(vectors) || !vectors.every(validCommand)
        || !Array.isArray(targets) || ![0, 8].includes(targets.length) || !targets.every(Number.isFinite)
      ) {
        // Dropping one record or filtering motor values would silently change the import.
        throw new Error(`Échantillon ${index + 1} invalide. Dataset inchangé.`);
      }
      return { ...sample, vectorTargetsDeg: vectors, motorTargetsDeg: targets };
    }),
  };
}

function downloadJson(filename: string, value: unknown): void {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 800);
}

function summarizeStepCounts(samples: TrainingSampleRecord[]): Record<string, number> {
  return samples.reduce<Record<string, number>>((acc, sample) => {
    acc[sample.stepId] = (acc[sample.stepId] ?? 0) + 1;
    return acc;
  }, {});
}

function buildCoverage(records: TrainingSampleRecord[]): OrientationMeta | null {
  // Early exports can omit orientation metadata. Never invent zero angles.
  const samples = records.filter(({ orientation }) => orientation &&
    [orientation.yawDeg, orientation.pitchDeg, orientation.rollDeg, orientation.palmScale].every(Number.isFinite));
  if (samples.length === 0) {
    return null;
  }

  const yawValues = samples.map((sample) => sample.orientation.yawDeg);
  const pitchValues = samples.map((sample) => sample.orientation.pitchDeg);
  const rollValues = samples.map((sample) => sample.orientation.rollDeg);
  const scaleValues = samples.map((sample) => sample.orientation.palmScale);

  return {
    yawDeg: round(Math.max(...yawValues) - Math.min(...yawValues), 3),
    pitchDeg: round(Math.max(...pitchValues) - Math.min(...pitchValues), 3),
    rollDeg: round(Math.max(...rollValues) - Math.min(...rollValues), 3),
    palmScale: round(Math.max(...scaleValues) - Math.min(...scaleValues), 6),
    centerX: 0,
    centerY: 0,
    centerZ: 0,
  };
}

function buildDefaultPoseJson(
  hand: HandName,
  steps: TrainingStep[],
  resolver?: (hand: HandName, outputs: NormalizedFingerCommand[]) => PoseTargetResolution | null
): DefaultPoseJsonBundle {
  return {
    version: 'ai-hand-training-default-poses-v1',
    generatedAt: new Date().toISOString(),
    hand,
    steps: steps.map((step) => {
      const resolved = resolver?.(hand, step.outputs) ?? null;
      return {
        id: step.id,
        title: step.title,
        hint: step.hint,
        motionHint: step.motionHint,
        outputs: step.outputs.map((output) => ({
          close: round(output.close, 4),
          side: round(output.side, 4),
        })),
        vectorTargetsDeg: resolved?.vectorTargetsDeg?.map((entry) => ({
          close: round(entry.close, 4),
          side: round(entry.side, 4),
        })) ?? [],
        motorIds: Array.isArray(resolved?.motorIds)
          ? resolved!.motorIds.map((value) => Number(value)).filter((value) => Number.isFinite(value))
          : [],
        motorTargetsDeg: Array.isArray(resolved?.motorTargetsDeg)
          ? resolved!.motorTargetsDeg.map((value) => round(Number(value), 4)).filter((value) => Number.isFinite(value))
          : [],
      };
    }),
  };
}

function aggregateBufferedFrames(
  frames: BufferedCaptureFrame[],
  step: TrainingStep,
  hand: HandName,
  resolvedTargets: PoseTargetResolution | null
): TrainingSampleRecord | null {
  if (frames.length === 0) {
    return null;
  }

  const featureCount = frames[0]?.features.length ?? 0;
  if (featureCount <= 0) {
    return null;
  }

  const features = Array.from({ length: featureCount }, (_, index) =>
    round(medianNumber(frames.map((frame) => frame.features[index] ?? 0)), 6)
  );
  const capturedAt = new Date().toISOString();

  return {
    sampleId: `${step.id}-${hand}-${capturedAt}-aggregated`,
    hand,
    stepId: step.id,
    stepTitle: step.title,
    capturedAt,
    sampleIndex: 1,
    features,
    outputs: step.outputs.map((output) => ({
      close: round(output.close, 4),
      side: round(output.side, 4),
    })),
    normalizedLandmarks: normalizePoints(features),
    vectorTargetsDeg: resolvedTargets?.vectorTargetsDeg?.map((entry) => ({
      close: round(entry.close, 4),
      side: round(entry.side, 4),
    })) ?? [],
    motorTargetsDeg: Array.isArray(resolvedTargets?.motorTargetsDeg)
      ? resolvedTargets!.motorTargetsDeg.map((value) => round(value, 4))
      : [],
    orientation: {
      yawDeg: round(medianNumber(frames.map((frame) => frame.orientation.yawDeg)), 3),
      pitchDeg: round(medianNumber(frames.map((frame) => frame.orientation.pitchDeg)), 3),
      rollDeg: round(medianNumber(frames.map((frame) => frame.orientation.rollDeg)), 3),
      palmScale: round(medianNumber(frames.map((frame) => frame.orientation.palmScale)), 6),
      centerX: round(medianNumber(frames.map((frame) => frame.orientation.centerX)), 6),
      centerY: round(medianNumber(frames.map((frame) => frame.orientation.centerY)), 6),
      centerZ: round(medianNumber(frames.map((frame) => frame.orientation.centerZ)), 6),
    },
  };
}

function hasMotorTargets(sample: TrainingSampleRecord): boolean {
  return Array.isArray(sample.motorTargetsDeg) && sample.motorTargetsDeg.length === 8;
}

function countRawStepSamples(samples: TrainingSampleRecord[], hand: HandName, stepId: string): number {
  return samples.reduce((count, sample) => (
    sample.hand === hand && sample.stepId === stepId
      ? count + 1
      : count
  ), 0);
}

function countTrainableStepSamples(samples: TrainingSampleRecord[], hand: HandName, stepId: string): number {
  return samples.reduce((count, sample) => (
    sample.hand === hand && sample.stepId === stepId && TRAINING_STEP_ID_SET.has(sample.stepId) && hasMotorTargets(sample)
      ? count + 1
      : count
  ), 0);
}

function normalizeTrainingHistory(
  raw: Array<{
    epoch: number;
    label?: string | null;
    loss: number | null;
    val_loss: number | null;
    train_mae?: number | null;
    val_mae?: number | null;
    train_rmse?: number | null;
    val_rmse?: number | null;
  }> | null | undefined
): TrainingCurvePoint[] {
  if (!Array.isArray(raw)) {
    return [];
  }

  return raw.map((entry) => ({
    epoch: Number(entry.epoch ?? 0),
    label: typeof entry.label === 'string' ? entry.label : null,
    loss: Number.isFinite(Number(entry.loss)) ? Number(entry.loss) : null,
    valLoss: Number.isFinite(Number(entry.val_loss)) ? Number(entry.val_loss) : null,
    trainMae: Number.isFinite(Number(entry.train_mae)) ? Number(entry.train_mae) : null,
    valMae: Number.isFinite(Number(entry.val_mae)) ? Number(entry.val_mae) : null,
    trainRmse: Number.isFinite(Number(entry.train_rmse)) ? Number(entry.train_rmse) : null,
    valRmse: Number.isFinite(Number(entry.val_rmse)) ? Number(entry.val_rmse) : null,
  }));
}

function normalizeAugmentationSummary(
  raw:
    | NonNullable<NonNullable<MotorTrainingStatusPayload['summary']>['augmentation']>
    | NonNullable<NonNullable<NonNullable<MotorTrainingStatusPayload['summary']>['eda']>['augmentation_preview']>
    | null
    | undefined
): TrainingAugmentationSummary | null {
  if (!raw) {
    return null;
  }
  return {
    baseSamples: Number(raw.base_samples ?? 0),
    augmentedSamples: Number(raw.augmented_samples ?? 0),
    copiesPerSample: Number(raw.copies_per_sample ?? 0),
    noiseStdMin: round(Number(raw.noise_std_min ?? 0), 6),
    noiseStdMax: round(Number(raw.noise_std_max ?? 0), 6),
    globalScaleStd: round(Number(raw.global_scale_std ?? 0), 6),
    globalShiftStdXy: round(Number(raw.global_shift_std_xy ?? 0), 6),
    globalShiftStdZ: round(Number(raw.global_shift_std_z ?? 0), 6),
    landmarkDropoutProb: round(Number(raw.landmark_dropout_prob ?? 0), 6),
    sampleMultiplier: Number.isFinite(Number(raw.sample_multiplier)) ? round(Number(raw.sample_multiplier), 4) : undefined,
    meanSeparationDelta: Number.isFinite(Number(raw.mean_separation_delta)) ? round(Number(raw.mean_separation_delta), 4) : undefined,
    meanSpreadRatio: Number.isFinite(Number(raw.mean_spread_ratio)) ? round(Number(raw.mean_spread_ratio), 4) : undefined,
  };
}

function normalizeMetricStats(raw: { mean?: number; std?: number; min?: number; max?: number } | null | undefined): TrainingMetricStats | null {
  if (!raw) {
    return null;
  }
  return {
    mean: round(Number(raw.mean ?? 0), 4),
    std: round(Number(raw.std ?? 0), 4),
    min: round(Number(raw.min ?? 0), 4),
    max: round(Number(raw.max ?? 0), 4),
  };
}

function normalizeEdaSnapshot(
  raw:
    | NonNullable<NonNullable<NonNullable<MotorTrainingStatusPayload['summary']>['eda']>['before']>
    | NonNullable<NonNullable<NonNullable<MotorTrainingStatusPayload['summary']>['eda']>['after']>
    | null
    | undefined
): TrainingEdaSnapshot | null {
  if (!raw) {
    return null;
  }
  return {
    sampleCount: Number(raw.sample_count ?? 0),
    poseCount: Number(raw.pose_count ?? 0),
    nearestNeighborPoseAccuracy: round(Number(raw.nearest_neighbor_pose_accuracy ?? 0), 4),
    meanWithinSpread: round(Number(raw.mean_within_spread ?? 0), 4),
    meanNearestDistance: round(Number(raw.mean_nearest_distance ?? 0), 4),
    meanSeparationScore: round(Number(raw.mean_separation_score ?? 0), 4),
    medianSeparationScore: round(Number(raw.median_separation_score ?? 0), 4),
    topOverlapRisks: Array.isArray(raw.top_overlap_risks)
      ? raw.top_overlap_risks.map((risk) => ({
          stepId: String(risk.step_id || ''),
          count: Number(risk.count ?? 0),
          withinSpread: round(Number(risk.within_spread ?? 0), 4),
          nearestStepId: String(risk.nearest_step_id || ''),
          nearestDistance: round(Number(risk.nearest_distance ?? 0), 4),
          separationScore: round(Number(risk.separation_score ?? 0), 4),
          nearestNeighborAccuracy: round(Number(risk.nearest_neighbor_accuracy ?? 0), 4),
        }))
      : [],
    pca: {
      explainedVarianceRatio: [
        round(Number(raw.pca?.explained_variance_ratio?.[0] ?? 0), 4),
        round(Number(raw.pca?.explained_variance_ratio?.[1] ?? 0), 4),
      ],
      points: Array.isArray(raw.pca?.points)
        ? raw.pca!.points.map((point) => ({
            stepId: String(point.step_id || ''),
            kind: String(point.kind || 'base') === 'aug' ? 'aug' : 'base',
            x: round(Number(point.x ?? 0), 4),
            y: round(Number(point.y ?? 0), 4),
          }))
        : [],
    },
  };
}

function normalizeEdaSummary(
  raw: NonNullable<NonNullable<MotorTrainingStatusPayload['summary']>['eda']> | null | undefined
): TrainingEdaSummary | null {
  if (!raw) {
    return null;
  }
  return {
    before: normalizeEdaSnapshot(raw.before),
    after: normalizeEdaSnapshot(raw.after),
    augmentationPreview: normalizeAugmentationSummary(raw.augmentation_preview),
  };
}

function normalizeTrainingSummary(
  raw: NonNullable<MotorTrainingStatusPayload['summary']>
): TrainingRunSummary {
  return {
    modelName: String(raw.model_name || ''),
    modelLabel: String(raw.model_label || raw.model_name || 'Modele'),
    trainMae: finiteMetricOrNull(raw.train_mae) ?? 0,
    valMae: finiteMetricOrNull(raw.val_mae),
    trainRmse: finiteMetricOrNull(raw.train_rmse),
    valRmse: finiteMetricOrNull(raw.val_rmse),
    testMae: finiteMetricOrNull(raw.test_mae),
    testRmse: finiteMetricOrNull(raw.test_rmse),
    epochs: Number(raw.epochs ?? 0),
    artifactPath: String(raw.artifact_path || ''),
    trainSampleCount: Number(raw.train_sample_count ?? 0),
    valSampleCount: Number(raw.val_sample_count ?? 0),
    testSampleCount: Number(raw.test_sample_count ?? 0),
    validationStrategy: String(raw.validation_strategy || ''),
    cvFoldCount: Number(raw.cv_fold_count ?? 0),
    cvRepeatCount: Number(raw.cv_repeat_count ?? 0),
    cvRunCount: Number(raw.cv_run_count ?? 0),
    augmentation: normalizeAugmentationSummary(raw.augmentation),
    eda: normalizeEdaSummary(raw.eda),
    candidates: normalizeTrainingModels(raw.candidates),
  };
}

function normalizeTrainingModels(
  raw: MotorTrainingStatusPayload['models'] | NonNullable<NonNullable<MotorTrainingStatusPayload['summary']>['candidates']> | null | undefined
): TrainingModelSummary[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  return raw.map((candidate) => ({
    modelName: String(candidate.model_name || ''),
    label: String(candidate.label || candidate.model_name || 'Model'),
    status: String(candidate.status || 'unknown'),
    phase: candidate.phase ? String(candidate.phase) : null,
    message: candidate.message ? String(candidate.message) : null,
    artifactPath: String(candidate.artifact_path || ''),
    trainMae: finiteMetricOrNull(candidate.train_mae),
    valMae: finiteMetricOrNull(candidate.val_mae),
    trainRmse: finiteMetricOrNull(candidate.train_rmse),
    valRmse: finiteMetricOrNull(candidate.val_rmse),
    testMae: finiteMetricOrNull(candidate.test_mae),
    testRmse: finiteMetricOrNull(candidate.test_rmse),
    epochs: Number(candidate.epochs ?? 0),
    bestIteration: finiteMetricOrNull(candidate.best_iteration, 0),
    error: candidate.error ? String(candidate.error) : null,
    history: normalizeTrainingHistory(candidate.history),
    finalHistory: normalizeTrainingHistory(candidate.final_history),
    cvFoldCount: Number(candidate.cv_fold_count ?? 0),
    cvRepeatCount: Number(candidate.cv_repeat_count ?? 0),
    cvRunCount: Number(candidate.cv_run_count ?? 0),
    cvRunsCompleted: Number(candidate.cv_runs_completed ?? 0),
    progressEpoch: Number(candidate.epoch ?? 0),
    progressTotalEpochs: Number(candidate.total_epochs ?? 0),
    augmentation: normalizeAugmentationSummary(candidate.augmentation),
    cvTrainMae: normalizeMetricStats(candidate.cv_train_mae),
    cvValMae: normalizeMetricStats(candidate.cv_val_mae),
    cvTrainRmse: normalizeMetricStats(candidate.cv_train_rmse),
    cvValRmse: normalizeMetricStats(candidate.cv_val_rmse),
    foldRuns: Array.isArray(candidate.fold_runs)
      ? candidate.fold_runs.map((run) => ({
          repeatIndex: Number(run.repeat_index ?? 0),
          repeatCount: Number(run.repeat_count ?? 0),
          foldIndex: Number(run.fold_index ?? 0),
          foldCount: Number(run.fold_count ?? 0),
          trainSampleCount: Number(run.train_sample_count ?? 0),
          valSampleCount: Number(run.val_sample_count ?? 0),
          trainMae: round(Number(run.train_mae ?? 0), 4),
          valMae: round(Number(run.val_mae ?? 0), 4),
          trainRmse: round(Number(run.train_rmse ?? 0), 4),
          valRmse: round(Number(run.val_rmse ?? 0), 4),
          bestIteration: Number(run.best_iteration ?? 0),
        }))
      : [],
  }));
}

function normalizeTrainingSessions(
  raw: MotorTrainingSessionsPayload | null | undefined,
  hand: HandName
): TrainingSessionRecord[] {
  if (!raw || !Array.isArray(raw.sessions)) {
    return [];
  }

  return raw.sessions
    .filter((session) => session && session.hand === hand)
    .map((session) => ({
      sessionId: String(session.session_id || ''),
      hand,
      createdAt: String(session.created_at || ''),
      sampleCount: Number(session.sample_count ?? 0),
      featureCount: Number(session.feature_count ?? 0),
      summary: session.summary ? normalizeTrainingSummary(session.summary) : null,
    }))
    .sort((a, b) => String(b.createdAt).localeCompare(String(a.createdAt)));
}

function euclideanDistance(a: number[], b: number[]): number {
  const length = Math.min(a.length, b.length);
  let sum = 0;
  for (let index = 0; index < length; index += 1) {
    const diff = (a[index] ?? 0) - (b[index] ?? 0);
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}

function buildPoseEdaRows(samples: TrainingSampleRecord[], steps: TrainingStep[]): PoseEdaRow[] {
  const grouped = new Map<string, TrainingSampleRecord[]>();
  samples.forEach((sample) => {
    const current = grouped.get(sample.stepId) ?? [];
    current.push(sample);
    grouped.set(sample.stepId, current);
  });

  const centroids = new Map<string, number[]>();
  grouped.forEach((group, stepId) => {
    const featureCount = group[0]?.features.length ?? 0;
    const centroid = Array.from({ length: featureCount }, (_, index) =>
      group.reduce((sum, sample) => sum + Number(sample.features[index] ?? 0), 0) / Math.max(1, group.length)
    );
    centroids.set(stepId, centroid);
  });

  return steps
    .map((step) => {
      const group = grouped.get(step.id) ?? [];
      if (group.length === 0) {
        return {
          stepId: step.id,
          title: step.title,
          count: 0,
          withinSpread: 0,
          nearestDistance: 0,
          separationScore: 0,
        };
      }

      const centroid = centroids.get(step.id) ?? [];
      const withinSpread = group.length > 0
        ? group.reduce((sum, sample) => sum + euclideanDistance(sample.features, centroid), 0) / group.length
        : 0;
      const otherDistances = steps
        .filter((otherStep) => otherStep.id !== step.id && centroids.has(otherStep.id))
        .map((otherStep) => euclideanDistance(centroid, centroids.get(otherStep.id) ?? []));
      const nearestDistance = otherDistances.length > 0 ? Math.min(...otherDistances) : 0;
      const separationScore = nearestDistance > 0 ? nearestDistance / Math.max(1e-6, withinSpread) : 0;
      return {
        stepId: step.id,
        title: step.title,
        count: group.length,
        withinSpread: round(withinSpread, 4),
        nearestDistance: round(nearestDistance, 4),
        separationScore: round(separationScore, 4),
      };
    })
    .sort((a, b) => a.separationScore - b.separationScore);
}

function buildPoseOverlapRisks(rows: PoseEdaRow[], steps: TrainingStep[], samples: TrainingSampleRecord[]): PoseOverlapRisk[] {
  const grouped = new Map<string, TrainingSampleRecord[]>();
  samples.forEach((sample) => {
    const current = grouped.get(sample.stepId) ?? [];
    current.push(sample);
    grouped.set(sample.stepId, current);
  });
  const centroids = new Map<string, number[]>();
  grouped.forEach((group, stepId) => {
    const featureCount = group[0]?.features.length ?? 0;
    centroids.set(
      stepId,
      Array.from({ length: featureCount }, (_, index) =>
        group.reduce((sum, sample) => sum + Number(sample.features[index] ?? 0), 0) / Math.max(1, group.length)
      )
    );
  });
  const rowMap = new Map(rows.map((row) => [row.stepId, row]));
  const risks: PoseOverlapRisk[] = [];
  for (let i = 0; i < steps.length; i += 1) {
    for (let j = i + 1; j < steps.length; j += 1) {
      const left = steps[i];
      const right = steps[j];
      const leftCentroid = centroids.get(left.id);
      const rightCentroid = centroids.get(right.id);
      if (!leftCentroid || !rightCentroid) {
        continue;
      }
      const leftSpread = rowMap.get(left.id)?.withinSpread ?? 0;
      const rightSpread = rowMap.get(right.id)?.withinSpread ?? 0;
      const centroidDistance = euclideanDistance(leftCentroid, rightCentroid);
      const overlapScore = centroidDistance / Math.max(1e-6, (leftSpread + rightSpread) * 0.5);
      risks.push({
        leftStepId: left.id,
        rightStepId: right.id,
        leftTitle: left.title,
        rightTitle: right.title,
        centroidDistance: round(centroidDistance, 4),
        overlapScore: round(overlapScore, 4),
      });
    }
  }
  return risks.sort((a, b) => a.overlapScore - b.overlapScore).slice(0, 8);
}

function buildChartSeries(
  history: TrainingCurvePoint[],
  keys: Array<{ key: TrainingCurveMetricKey; label: string; color: string; dash?: string }>,
  width: number,
  height: number
): {
  series: Array<{ label: string; color: string; dash?: string; points: string }>;
  min: number;
  max: number;
} | null {
  const allValues = keys.flatMap(({ key }) =>
    history
      .map((point) => point[key])
      .filter((value): value is number => value !== null && Number.isFinite(value))
  );
  if (allValues.length === 0) {
    return null;
  }

  const minValue = Math.min(...allValues);
  const maxValue = Math.max(...allValues);
  const span = Math.max(1e-6, maxValue - minValue);
  const series: Array<{ label: string; color: string; dash?: string; points: string }> = [];
  keys.forEach(({ key, label, color, dash }) => {
      const values = history
        .map((point) => point[key])
        .filter((value): value is number => value !== null && Number.isFinite(value));
      if (values.length === 0) {
        return;
      }

      let fallback = values[0];
      const points = history
        .map((point, index) => {
          const rawValue = point[key];
          const value = rawValue !== null && Number.isFinite(rawValue) ? rawValue : fallback;
          fallback = value;
          const x = history.length <= 1 ? width * 0.5 : (index / (history.length - 1)) * width;
          const y = height - ((value - minValue) / span) * height;
          return `${round(x, 2)},${round(y, 2)}`;
        })
        .join(' ');
      series.push({ label, color, dash, points });
    });

  if (series.length === 0) {
    return null;
  }

  return {
    series,
    min: round(minValue, 4),
    max: round(maxValue, 4),
  };
}

function buildComparisonBars(
  candidates: TrainingModelSummary[],
  width: number,
  height: number
): {
  width: number;
  bars: Array<{ key: string; x: number; y: number; width: number; height: number; color: string; label: string; value: number }>;
  labels: Array<{ x: number; label: string }>;
  baseline: number;
  maxValue: number;
} | null {
  const rows = candidates.filter(
    (candidate) =>
      candidate.status === 'done'
      && (
        (candidate.valMae !== null && Number.isFinite(Number(candidate.valMae)))
        || (candidate.valRmse !== null && Number.isFinite(Number(candidate.valRmse)))
      )
  );
  if (rows.length === 0) {
    return null;
  }

  const values = rows.flatMap((candidate) =>
    [candidate.valMae, candidate.testMae, candidate.valRmse, candidate.testRmse]
      .filter((value): value is number => value !== null && Number.isFinite(Number(value)))
  );
  const maxValue = Math.max(...values, 1);
  const chartWidth = Math.max(width, rows.length * 112);
  const chartTop = 12;
  const baseline = height - 34;
  const usableHeight = baseline - chartTop;
  const groupWidth = chartWidth / rows.length;
  const barWidth = Math.min(18, Math.max(12, groupWidth * 0.13));
  const innerGap = Math.max(4, barWidth * 0.28);
  const bars: Array<{ key: string; x: number; y: number; width: number; height: number; color: string; label: string; value: number }> = [];
  const labels: Array<{ x: number; label: string }> = [];

  rows.forEach((candidate, index) => {
    const centerX = index * groupWidth + groupWidth * 0.5;
    const label = shortModelLabel(candidate.modelName || candidate.label);
    labels.push({ x: round(centerX, 2), label });

    [
      { key: 'val-mae', value: candidate.valMae, label: 'CV val MAE', color: '#0f766e', offset: -(barWidth * 2 + innerGap * 1.5) },
      { key: 'test-mae', value: candidate.testMae, label: 'Test MAE', color: '#14b8a6', offset: -(barWidth + innerGap * 0.5) },
      { key: 'val-rmse', value: candidate.valRmse, label: 'CV val RMSE', color: '#ea580c', offset: innerGap * 0.5 },
      { key: 'test-rmse', value: candidate.testRmse, label: 'Test RMSE', color: '#f59e0b', offset: barWidth + innerGap * 1.5 },
    ].forEach((entry) => {
      if (entry.value === null || !Number.isFinite(entry.value)) {
        return;
      }
      const barHeight = (entry.value / maxValue) * usableHeight;
      bars.push({
        key: `${label}-${entry.key}`,
        x: round(centerX + entry.offset, 2),
        y: round(baseline - barHeight, 2),
        width: round(barWidth, 2),
        height: round(barHeight, 2),
        color: entry.color,
        label: entry.label,
        value: round(entry.value, 3),
      });
    });
  });

  return {
    width: chartWidth,
    bars,
    labels,
    baseline,
    maxValue: round(maxValue, 3),
  };
}

function meanNumberOrNull(values: number[]): number | null {
  if (values.length === 0) {
    return null;
  }
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function lastFiniteMetric(history: TrainingCurvePoint[], key: TrainingCurveMetricKey): number | null {
  for (let index = history.length - 1; index >= 0; index -= 1) {
    const value = history[index]?.[key];
    if (value !== null && Number.isFinite(value)) {
      return Number(value);
    }
  }
  return null;
}

function currentValidationMetric(
  candidate: TrainingModelSummary,
  metric: 'mae' | 'rmse'
): { value: number | null; source: string } {
  const stats = metric === 'mae' ? candidate.cvValMae : candidate.cvValRmse;
  if (stats && Number.isFinite(stats.mean)) {
    return { value: round(stats.mean, 4), source: 'cv mean' };
  }

  const foldValues = candidate.foldRuns
    .map((run) => (metric === 'mae' ? run.valMae : run.valRmse))
    .filter((value): value is number => Number.isFinite(value));
  const foldMean = meanNumberOrNull(foldValues);
  if (foldMean !== null) {
    return { value: round(foldMean, 4), source: 'cv live' };
  }

  const curveHistory = candidate.finalHistory.length > 0 ? candidate.finalHistory : candidate.history;
  const curveValue = lastFiniteMetric(curveHistory, metric === 'mae' ? 'valMae' : 'valRmse');
  if (curveValue !== null) {
    return {
      value: round(curveValue, 4),
      source: candidate.phase === 'final_fit' ? 'final fit' : 'val curve',
    };
  }

  const fallback = metric === 'mae' ? candidate.valMae : candidate.valRmse;
  if (fallback !== null && Number.isFinite(fallback)) {
    return { value: round(fallback, 4), source: 'final' };
  }

  return { value: null, source: 'pending' };
}

function candidateProgressRatio(candidate: TrainingModelSummary): number {
  if (candidate.status === 'done' || candidate.status === 'error') {
    return 1;
  }
  const cvRuns = Math.max(0, Number(candidate.cvRunCount ?? 0));
  const cvCompleted = clamp(Number(candidate.cvRunsCompleted ?? 0), 0, cvRuns || Number.POSITIVE_INFINITY);
  const epochTotal = Math.max(0, Number(candidate.progressTotalEpochs ?? 0));
  const epochDone = clamp(Number(candidate.progressEpoch ?? 0), 0, epochTotal || Number.POSITIVE_INFINITY);

  if (cvRuns > 0 && epochTotal > 0 && candidate.phase === 'final_fit') {
    return clamp((cvCompleted + epochDone / epochTotal) / (cvRuns + 1), 0, 1);
  }
  if (cvRuns > 0) {
    return clamp(cvCompleted / cvRuns, 0, 1);
  }
  if (epochTotal > 0) {
    return clamp(epochDone / epochTotal, 0, 1);
  }
  return 0;
}

function candidateProgressLabel(candidate: TrainingModelSummary): string {
  if (candidate.phase === 'cross_validation' && (candidate.cvRunCount ?? 0) > 0) {
    return `${candidate.cvRunsCompleted ?? 0}/${candidate.cvRunCount} CV`;
  }
  if ((candidate.progressTotalEpochs ?? 0) > 0) {
    return `${candidate.progressEpoch ?? 0}/${candidate.progressTotalEpochs}`;
  }
  if ((candidate.cvRunCount ?? 0) > 0) {
    return `${candidate.cvRunsCompleted ?? 0}/${candidate.cvRunCount} CV`;
  }
  return candidate.status;
}

function buildLiveLeaderboardBars(
  candidates: TrainingModelSummary[],
  width: number,
  height: number
): {
  width: number;
  bars: Array<{ key: string; x: number; y: number; width: number; height: number; color: string; label: string; value: number; detail: string }>;
  labels: Array<{ x: number; label: string; rank: number }>;
  baseline: number;
  maxValue: number;
} | null {
  const rows = candidates
    .map((candidate) => {
      const mae = currentValidationMetric(candidate, 'mae');
      const rmse = currentValidationMetric(candidate, 'rmse');
      return {
        candidate,
        mae,
        rmse,
      };
    })
    .filter((row) => row.mae.value !== null || row.rmse.value !== null);

  if (rows.length === 0) {
    return null;
  }

  rows.sort((left, right) => {
    const leftMae = left.mae.value ?? Number.POSITIVE_INFINITY;
    const rightMae = right.mae.value ?? Number.POSITIVE_INFINITY;
    if (leftMae !== rightMae) {
      return leftMae - rightMae;
    }
    const leftRmse = left.rmse.value ?? Number.POSITIVE_INFINITY;
    const rightRmse = right.rmse.value ?? Number.POSITIVE_INFINITY;
    return leftRmse - rightRmse;
  });

  const values = rows.flatMap((row) => [row.mae.value, row.rmse.value].filter((value): value is number => value !== null));
  const maxValue = Math.max(...values, 1);
  const chartWidth = Math.max(width, rows.length * 104);
  const chartTop = 16;
  const baseline = height - 38;
  const usableHeight = baseline - chartTop;
  const groupWidth = chartWidth / rows.length;
  const barWidth = Math.min(22, Math.max(14, groupWidth * 0.18));
  const gap = Math.max(6, barWidth * 0.45);
  const bars: Array<{ key: string; x: number; y: number; width: number; height: number; color: string; label: string; value: number; detail: string }> = [];
  const labels: Array<{ x: number; label: string; rank: number }> = [];

  rows.forEach((row, index) => {
    const centerX = index * groupWidth + groupWidth * 0.5;
    const label = shortModelLabel(row.candidate.modelName || row.candidate.label);
    labels.push({ x: round(centerX, 2), label, rank: index + 1 });

    [
      { key: 'live-val-mae', value: row.mae.value, source: row.mae.source, color: '#0f766e', label: 'current val MAE', offset: -(barWidth * 0.5 + gap * 0.5) },
      { key: 'live-val-rmse', value: row.rmse.value, source: row.rmse.source, color: '#f59e0b', label: 'current val RMSE', offset: barWidth * 0.5 + gap * 0.5 },
    ].forEach((entry) => {
      if (entry.value === null || !Number.isFinite(entry.value)) {
        return;
      }
      const barHeight = (entry.value / maxValue) * usableHeight;
      bars.push({
        key: `${label}-${entry.key}`,
        x: round(centerX + entry.offset - barWidth * 0.5, 2),
        y: round(baseline - barHeight, 2),
        width: round(barWidth, 2),
        height: round(barHeight, 2),
        color: entry.color,
        label: entry.label,
        value: round(entry.value, 3),
        detail: `${row.candidate.label} · ${entry.label} · ${entry.source} · ${row.candidate.status}`,
      });
    });
  });

  return {
    width: chartWidth,
    bars,
    labels,
    baseline,
    maxValue: round(maxValue, 3),
  };
}

function shortModelLabel(modelName: string): string {
  const key = String(modelName || '').trim().toLowerCase();
  if (key === 'mlp') {
    return 'MLP';
  }
  if (key === 'mlp_v2') {
    return 'MLPv2';
  }
  if (key === 'landmark_mixer') {
    return 'LMX';
  }
  if (key === 'xgboost') {
    return 'XGB';
  }
  if (key === 'knn') {
    return 'kNN';
  }
  if (key === 'ridge') {
    return 'Ridge';
  }
  if (key === 'pls') {
    return 'PLS';
  }
  if (key === 'extra_trees') {
    return 'ET';
  }
  return modelName.slice(0, 10) || 'Model';
}

function stepColor(stepId: string, steps: TrainingStep[], kind: 'base' | 'aug' = 'base'): string {
  const index = Math.max(0, steps.findIndex((step) => step.id === stepId));
  const hue = (index * 37) % 360;
  const saturation = kind === 'aug' ? 70 : 82;
  const lightness = kind === 'aug' ? 58 : 44;
  return `hsl(${hue} ${saturation}% ${lightness}%)`;
}

function buildPcaScatterChart(
  snapshot: TrainingEdaSnapshot | null,
  steps: TrainingStep[],
  width: number,
  height: number
): {
  width: number;
  height: number;
  explainedVariance: [number, number];
  points: Array<{ key: string; cx: number; cy: number; color: string; opacity: number; radius: number }>;
  axis: { midX: number; midY: number };
} | null {
  if (!snapshot || snapshot.pca.points.length === 0) {
    return null;
  }

  const leftPad = 26;
  const rightPad = 18;
  const topPad = 16;
  const bottomPad = 18;
  const plotWidth = width - leftPad - rightPad;
  const plotHeight = height - topPad - bottomPad;
  const xs = snapshot.pca.points.map((point) => point.x);
  const ys = snapshot.pca.points.map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(1e-6, maxX - minX);
  const spanY = Math.max(1e-6, maxY - minY);
  const toX = (value: number): number => leftPad + ((value - minX) / spanX) * plotWidth;
  const toY = (value: number): number => topPad + plotHeight - ((value - minY) / spanY) * plotHeight;

  return {
    width,
    height,
    explainedVariance: snapshot.pca.explainedVarianceRatio,
    points: snapshot.pca.points.map((point, index) => ({
      key: `${point.stepId}-${point.kind}-${index}`,
      cx: round(toX(point.x), 2),
      cy: round(toY(point.y), 2),
      color: stepColor(point.stepId, steps, point.kind),
      opacity: point.kind === 'aug' ? 0.34 : 0.7,
      radius: point.kind === 'aug' ? 2.1 : 2.9,
    })),
    axis: {
      midX: round(toX(0), 2),
      midY: round(toY(0), 2),
    },
  };
}

function edaRiskColor(score: number): string {
  if (score < 1) {
    return '#dc2626';
  }
  if (score < 2) {
    return '#ea580c';
  }
  return '#0f766e';
}

function buildPoseMetricDotChart(
  rows: PoseEdaRow[],
  width: number
): {
  width: number;
  height: number;
  baselineY: number;
  ticks: Array<{ value: number; x: number }>;
  rows: Array<{
    key: string;
    label: string;
    y: number;
    withinX: number;
    nearestX: number;
    withinSpread: number;
    nearestDistance: number;
    separationScore: number;
    color: string;
  }>;
} | null {
  const activeRows = rows.filter((row) => row.count > 0);
  if (activeRows.length === 0) {
    return null;
  }

  const chartWidth = Math.max(width, 900);
  const leftPad = 240;
  const rightPad = 18;
  const topPad = 18;
  const bottomPad = 26;
  const rowGap = 24;
  const maxValue = Math.max(
    1,
    ...activeRows.flatMap((row) => [row.withinSpread, row.nearestDistance])
  ) * 1.12;
  const plotWidth = Math.max(120, chartWidth - leftPad - rightPad);
  const baselineY = topPad + activeRows.length * rowGap;
  const height = baselineY + bottomPad;
  const toX = (value: number): number => leftPad + (Math.max(0, value) / maxValue) * plotWidth;
  const ticks = Array.from({ length: 5 }, (_, index) => {
    const value = (maxValue / 4) * index;
    return {
      value: round(value, 2),
      x: round(toX(value), 2),
    };
  });

  return {
    width: chartWidth,
    height,
    baselineY,
    ticks,
    rows: activeRows.map((row, index) => ({
      key: row.stepId,
      label: row.title,
      y: round(topPad + index * rowGap + rowGap * 0.5, 2),
      withinX: round(toX(row.withinSpread), 2),
      nearestX: round(toX(row.nearestDistance), 2),
      withinSpread: row.withinSpread,
      nearestDistance: row.nearestDistance,
      separationScore: row.separationScore,
      color: edaRiskColor(row.separationScore),
    })),
  };
}

function buildPoseSeparationDotChart(
  rows: PoseEdaRow[],
  width: number
): {
  width: number;
  height: number;
  baselineY: number;
  ticks: Array<{ value: number; x: number }>;
  thresholdXs: Array<{ value: number; x: number }>;
  rows: Array<{
    key: string;
    label: string;
    y: number;
    x: number;
    separationScore: number;
    count: number;
    color: string;
  }>;
} | null {
  const activeRows = rows.filter((row) => row.count > 0);
  if (activeRows.length === 0) {
    return null;
  }

  const chartWidth = Math.max(width, 900);
  const leftPad = 240;
  const rightPad = 18;
  const topPad = 18;
  const bottomPad = 26;
  const rowGap = 24;
  const maxValue = Math.max(2.5, ...activeRows.map((row) => row.separationScore)) * 1.08;
  const plotWidth = Math.max(120, chartWidth - leftPad - rightPad);
  const baselineY = topPad + activeRows.length * rowGap;
  const height = baselineY + bottomPad;
  const toX = (value: number): number => leftPad + (Math.max(0, value) / maxValue) * plotWidth;
  const ticks = Array.from({ length: 5 }, (_, index) => {
    const value = (maxValue / 4) * index;
    return {
      value: round(value, 2),
      x: round(toX(value), 2),
    };
  });

  return {
    width: chartWidth,
    height,
    baselineY,
    ticks,
    thresholdXs: [1, 2].map((value) => ({ value, x: round(toX(value), 2) })),
    rows: activeRows.map((row, index) => ({
      key: row.stepId,
      label: row.title,
      y: round(topPad + index * rowGap + rowGap * 0.5, 2),
      x: round(toX(row.separationScore), 2),
      separationScore: row.separationScore,
      count: row.count,
      color: edaRiskColor(row.separationScore),
    })),
  };
}

function buildOverlapPairDotChart(
  risks: PoseOverlapRisk[],
  width: number
): {
  width: number;
  height: number;
  baselineY: number;
  ticks: Array<{ value: number; x: number }>;
  thresholdXs: Array<{ value: number; x: number }>;
  rows: Array<{
    key: string;
    label: string;
    y: number;
    x: number;
    overlapScore: number;
    centroidDistance: number;
    color: string;
  }>;
} | null {
  if (risks.length === 0) {
    return null;
  }

  const chartWidth = Math.max(width, 980);
  const leftPad = 320;
  const rightPad = 18;
  const topPad = 18;
  const bottomPad = 26;
  const rowGap = 24;
  const maxValue = Math.max(2.5, ...risks.map((risk) => risk.overlapScore)) * 1.08;
  const plotWidth = Math.max(120, chartWidth - leftPad - rightPad);
  const baselineY = topPad + risks.length * rowGap;
  const height = baselineY + bottomPad;
  const toX = (value: number): number => leftPad + (Math.max(0, value) / maxValue) * plotWidth;
  const ticks = Array.from({ length: 5 }, (_, index) => {
    const value = (maxValue / 4) * index;
    return {
      value: round(value, 2),
      x: round(toX(value), 2),
    };
  });

  return {
    width: chartWidth,
    height,
    baselineY,
    ticks,
    thresholdXs: [1, 2].map((value) => ({ value, x: round(toX(value), 2) })),
    rows: risks.map((risk, index) => ({
      key: `${risk.leftTitle}-${risk.rightTitle}`,
      label: `${risk.leftTitle} / ${risk.rightTitle}`,
      y: round(topPad + index * rowGap + rowGap * 0.5, 2),
      x: round(toX(risk.overlapScore), 2),
      overlapScore: risk.overlapScore,
      centroidDistance: risk.centroidDistance,
      color: edaRiskColor(risk.overlapScore),
    })),
  };
}

export default function AIHandTrainingPanel({
  defaultHand = 'right',
  connected = false,
  onResolvePoseTargets,
  onPreviewPose,
  onEvent,
  onError,
}: AIHandTrainingPanelProps): JSX.Element {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const datasetImportInputRef = useRef<HTMLInputElement | null>(null);
  const handsRef = useRef<MediaPipeHands | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const pendingFrameRef = useRef<boolean>(false);
  const runningRef = useRef<boolean>(false);
  const cameraGeneration = useRef(0);
  const openingCamera = useRef(false);
  const [cameraPending, setCameraPending] = useState(false);
  const guidedTimeoutRef = useRef<number | null>(null);
  const captureBufferRef = useRef<BufferedCaptureFrame[]>([]);
  const saveDatasetRef = useRef<((next: TrainingDataset) => Promise<void>) | null>(null);
  const loadedDatasetRef = useRef<TrainingDataset | null>(null);
  const onEventRef = useRef<AIHandTrainingPanelProps['onEvent']>(onEvent);
  const onErrorRef = useRef<AIHandTrainingPanelProps['onError']>(onError);
  const onResolvePoseTargetsRef = useRef<AIHandTrainingPanelProps['onResolvePoseTargets']>(onResolvePoseTargets);
  const onPreviewPoseRef = useRef<AIHandTrainingPanelProps['onPreviewPose']>(onPreviewPose);
  const connectedRef = useRef<boolean>(connected);
  const selectedHandRef = useRef<HandName>(defaultHand);
  const processResultsRef = useRef<(results: MediaPipeResults) => void>(() => undefined);
  const captureRef = useRef<CaptureState>({
    active: false,
    stepIndex: 0,
    startedAt: 0,
    lastSampleAt: 0,
    sampleCount: 0,
    autoAdvance: true,
    guidedRun: false,
    autoRepeat: false,
    poseRepeat: 0,
    poseTargetCount: POSE_SAMPLE_TARGET,
  });

  const [selectedHand, setSelectedHand] = useState<HandName>(defaultHand);
  const [dataset, setDataset] = useState<TrainingDataset>(() => emptyDataset());
  const [datasetLoaded, setDatasetLoaded] = useState(false);
  const [datasetIssue, setDatasetIssue] = useState<'load' | 'save' | 'conflict' | null>(null);
  const [datasetLoadAttempt, setDatasetLoadAttempt] = useState(0);
  const [importing, setImporting] = useState(false);
  const datasetEditable = datasetLoaded && !datasetIssue && !importing;
  const [datasetStoragePath, setDatasetStoragePath] = useState<string>('');
  const [datasetStorageStatus, setDatasetStorageStatus] = useState<string>('Chargement du dataset...');
  const [running, setRunning] = useState<boolean>(false);
  const [mirror, setMirror] = useState<boolean>(true);
  const [autoAdvance] = useState<boolean>(false);
  const [status, setStatus] = useState<string>('Idle');
  const [detectedHand, setDetectedHand] = useState<CameraHand>('unknown');
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [captureActive, setCaptureActive] = useState<boolean>(false);
  const [guidedRunActive, setGuidedRunActive] = useState<boolean>(false);
  const [poseAutoRunActive, setPoseAutoRunActive] = useState<boolean>(false);
  const [guidedPaused, setGuidedPaused] = useState<boolean>(false);
  const [captureProgress, setCaptureProgress] = useState<number>(0);
  const [captureSamples, setCaptureSamples] = useState<number>(0);
  const [captureElapsedMs, setCaptureElapsedMs] = useState<number>(0);
  const [captureNote, setCaptureNote] = useState<string>('Aucune capture pour le moment.');
  const [liveFeatures, setLiveFeatures] = useState<number[] | null>(null);
  const [livePoints, setLivePoints] = useState<NormalizedPoint[]>([]);
  const [liveOrientation, setLiveOrientation] = useState<OrientationMeta | null>(null);
  const [activePanelTab, setActivePanelTab] = useState<'data' | 'eda' | 'training'>('data');
  const [edaBusy, setEdaBusy] = useState<boolean>(false);
  const [edaStatus, setEdaStatus] = useState<string>('No EDA generated yet.');
  const [generatedEdaSummary, setGeneratedEdaSummary] = useState<TrainingEdaSummary | null>(null);
  const [trainingBusy, setTrainingBusy] = useState<boolean>(false);
  const [trainingJobId, setTrainingJobId] = useState<string>('');
  const [trainingStatus, setTrainingStatus] = useState<string>('Modele non entraine.');
  const [trainingHistory, setTrainingHistory] = useState<TrainingCurvePoint[]>([]);
  const [trainingSummary, setTrainingSummary] = useState<TrainingRunSummary | null>(null);
  const [liveTrainingModels, setLiveTrainingModels] = useState<TrainingModelSummary[]>([]);
  const [trainingCompletedModels, setTrainingCompletedModels] = useState<number>(0);
  const [trainingTotalModels, setTrainingTotalModels] = useState<number>(0);
  const [trainingSessions, setTrainingSessions] = useState<TrainingSessionRecord[]>([]);
  const [trainingSessionsStatus, setTrainingSessionsStatus] = useState<string>('Chargement des sessions...');
  const [selectedTrainingSessionId, setSelectedTrainingSessionId] = useState<string>('');

  useEffect(() => {
    onEventRef.current = onEvent;
  }, [onEvent]);

  useEffect(() => {
    onErrorRef.current = onError;
  }, [onError]);

  useEffect(() => {
    onResolvePoseTargetsRef.current = onResolvePoseTargets;
  }, [onResolvePoseTargets]);

  useEffect(() => {
    onPreviewPoseRef.current = onPreviewPose;
  }, [onPreviewPose]);

  useEffect(() => {
    connectedRef.current = connected;
  }, [connected]);

  useEffect(() => {
    selectedHandRef.current = selectedHand;
  }, [selectedHand]);

  const emitTrainingDebug = useCallback(
    (event: string, payload?: Record<string, unknown>, level = 'INFO') => {
      const safePayload = payload ?? {};
      const consoleMethod = level === 'ERROR' ? console.error : level === 'WARN' ? console.warn : console.info;
      consoleMethod(`[AITraining] ${event}`, safePayload);
      if (event.startsWith('capture_') || event.startsWith('dataset_save_')) {
        const sampleInfo = typeof safePayload.sampleCount === 'number' ? ` · samples=${safePayload.sampleCount}` : '';
        onEventRef.current?.(`[AITraining] ${event}${sampleInfo}`);
      }
      void apiPost('/api/debug/frontend-log', {
        level,
        event: `ai_training_${event}`,
        payload: safePayload,
      }).catch(() => {
        // Never block capture flows on debug transport errors.
      });
    },
    []
  );

  const currentStep = TRAINING_STEPS[stepIndex] ?? TRAINING_STEPS[0];

  const clearGuidedTimeout = useCallback(() => {
    if (guidedTimeoutRef.current !== null) {
      window.clearTimeout(guidedTimeoutRef.current);
      guidedTimeoutRef.current = null;
    }
  }, []);

  const previewTrainingStep = useCallback(
    async (step: TrainingStep, options?: { setNoteOnError?: boolean }) => {
      if (!connectedRef.current || !onPreviewPoseRef.current) {
        return false;
      }
      try {
        await onPreviewPoseRef.current(selectedHandRef.current, step.outputs);
        return true;
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        if (options?.setNoteOnError) {
          setCaptureNote(`Preview main reelle impossible: ${message}`);
        }
        onErrorRef.current?.(message);
        return false;
      }
    },
    []
  );

  const selectTrainingStep = useCallback(
    (nextIndex: number) => {
      const nextStep = TRAINING_STEPS[nextIndex];
      if (!nextStep) {
        return;
      }
      setStepIndex(nextIndex);
      void previewTrainingStep(nextStep);
    },
    [previewTrainingStep]
  );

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
      ctx.clearRect(0, 0, width, height);
      ctx.save();
      if (mirror) {
        ctx.translate(width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, 0, 0, width, height);

      if (landmarks) {
        ctx.strokeStyle = 'rgba(0, 255, 186, 0.92)';
        ctx.lineWidth = 1.5;
        for (const [a, b] of HAND_CONNECTIONS) {
          const pointA = landmarks[a];
          const pointB = landmarks[b];
          if (!pointA || !pointB) {
            continue;
          }
          ctx.beginPath();
          ctx.moveTo(pointA.x * width, pointA.y * height);
          ctx.lineTo(pointB.x * width, pointB.y * height);
          ctx.stroke();
        }

        ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
        for (const point of landmarks) {
          ctx.beginPath();
          ctx.arc(point.x * width, point.y * height, 2.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.restore();
    },
    [mirror]
  );

  const stopCamera = useCallback(async () => {
    cameraGeneration.current += 1;
    openingCamera.current = false;
    setCameraPending(false);
    clearGuidedTimeout();
    runningRef.current = false;
    setRunning(false);

    if (rafRef.current) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }

    const stream = streamRef.current;
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
    }

    const hands = handsRef.current;
    handsRef.current = null;
    pendingFrameRef.current = false;
    captureRef.current.active = false;
    captureRef.current.guidedRun = false;
    captureRef.current.autoRepeat = false;
    captureBufferRef.current = [];
    setCaptureActive(false);
    setGuidedRunActive(false);
    setPoseAutoRunActive(false);
    setGuidedPaused(false);
    setCaptureProgress(0);
    setCaptureSamples(0);
    setCaptureElapsedMs(0);
    setDetectedHand('unknown');
    setLiveFeatures(null);
    setLivePoints([]);
    setLiveOrientation(null);
    setStatus('Camera stopped');
    if (hands?.close) {
      try {
        await hands.close();
      } catch {
        // Ignore teardown errors.
      }
    }
  }, [clearGuidedTimeout]);

  const finishCapture = useCallback(
    (completedIndex: number, frameCount: number) => {
      const completedStep = TRAINING_STEPS[completedIndex];
      const wasGuidedRun = captureRef.current.guidedRun;
      const wasAutoRepeat = captureRef.current.autoRepeat;
      const repeatCount = (captureRef.current.poseRepeat ?? 0) + 1;
      const poseTargetCount = Math.max(Number(captureRef.current.poseTargetCount ?? POSE_SAMPLE_TARGET), repeatCount);
      const needsMoreRepeats = (wasGuidedRun || wasAutoRepeat) && repeatCount < poseTargetCount;
      const canAdvanceToNext = wasGuidedRun && !needsMoreRepeats && completedIndex < TRAINING_STEPS.length - 1;
      captureRef.current.active = false;
      setCaptureActive(false);
      setCaptureProgress(100);
      setCaptureElapsedMs(CAPTURE_DURATION_MS);
      setStatus(needsMoreRepeats ? `${completedStep.title}: ${repeatCount}/${POSE_SAMPLE_TARGET}` : canAdvanceToNext ? 'Step complete' : 'Capture complete');
      setCaptureNote(`${completedStep.title}: echantillon ${repeatCount}/${POSE_SAMPLE_TARGET} sauvegarde (${frameCount} frames).`);
      onEventRef.current?.(`${completedStep.title}: sample ${repeatCount}/${POSE_SAMPLE_TARGET} captured for ${selectedHand}`);

      if (needsMoreRepeats) {
        clearGuidedTimeout();
        guidedTimeoutRef.current = window.setTimeout(() => {
          captureRef.current = {
            active: true,
            stepIndex: completedIndex,
            startedAt: performance.now(),
            lastSampleAt: 0,
            sampleCount: 0,
            autoAdvance: wasGuidedRun,
            guidedRun: wasGuidedRun,
            autoRepeat: wasAutoRepeat,
            poseRepeat: repeatCount,
            poseTargetCount,
          };
          captureBufferRef.current = [];
          setCaptureActive(true);
          setCaptureProgress(0);
          setCaptureSamples(0);
          setCaptureElapsedMs(0);
          if (wasAutoRepeat) {
            setStatus(`Prise auto ${repeatCount + 1}/${POSE_SAMPLE_TARGET}: ${completedStep.title}`);
            setCaptureNote(`${completedStep.title}: prise auto ${repeatCount + 1}/${POSE_SAMPLE_TARGET}. Relance immediate.`);
          } else {
            setStatus(`Capture ${repeatCount + 1}/${POSE_SAMPLE_TARGET}: ${completedStep.title}`);
            setCaptureNote(`${completedStep.title} — echantillon ${repeatCount + 1}/${POSE_SAMPLE_TARGET}. Varie legerement la pose.`);
          }
        }, wasAutoRepeat ? AUTO_POSE_GAP_MS : GUIDED_STEP_GAP_MS);
        return;
      }

      if (canAdvanceToNext) {
        const nextIndex = completedIndex + 1;
        const nextStep = TRAINING_STEPS[nextIndex];
        setStepIndex(nextIndex);
        if (nextStep) {
          void previewTrainingStep(nextStep);
        }
        setCaptureProgress(0);
        setCaptureSamples(0);
        setCaptureElapsedMs(0);
        setGuidedPaused(true);
        setStatus(`Pose terminée — ${completedStep.title} ${POSE_SAMPLE_TARGET}/${POSE_SAMPLE_TARGET}`);
        setCaptureNote(`${completedStep.title} terminée. Appuie sur "Pose suivante" pour continuer vers: ${nextStep.title}.`);
        onEventRef.current?.(`Pose ${completedStep.title} complete. Paused before ${nextStep.title}.`);
        return;
      }

      if (wasGuidedRun) {
        captureRef.current.guidedRun = false;
        setGuidedRunActive(false);
        setCaptureNote('Collecte automatique terminee. Tu peux exporter le dataset ou relancer une session.');
        return;
      }

      if (wasAutoRepeat) {
        captureRef.current.autoRepeat = false;
        setPoseAutoRunActive(false);
        setStatus(`Prise auto terminee: ${completedStep.title}`);
        setCaptureNote(`${completedStep.title} terminee. ${repeatCount}/${POSE_SAMPLE_TARGET} prises capturees.`);
        return;
      }

      if (captureRef.current.autoAdvance && completedIndex < TRAINING_STEPS.length - 1) {
        const nextIndex = completedIndex + 1;
        const nextStep = TRAINING_STEPS[nextIndex];
        setStepIndex(nextIndex);
        if (nextStep) {
          void previewTrainingStep(nextStep);
        }
      }
    },
    [clearGuidedTimeout, previewTrainingStep, selectedHand]
  );

  const processResults = useCallback(
    (results: MediaPipeResults) => {
      const landmarksList = Array.isArray(results.multiHandLandmarks) ? results.multiHandLandmarks : [];
      const handednessList = Array.isArray(results.multiHandedness) ? results.multiHandedness : [];

      let activeLandmarks: Landmark[] | null = null;
      let activeUserHand: CameraHand = 'unknown';

      for (let index = 0; index < landmarksList.length; index += 1) {
        const landmarks = landmarksList[index];
        const rawHand = parseCameraHandLabel(handednessList[index] ?? handednessList[0] ?? null);
        const userHand = mediaPipeLabelToUserHand(rawHand);

        if (!activeLandmarks) {
          activeLandmarks = landmarks ?? null;
          activeUserHand = userHand;
        }

        if (userHand === selectedHand) {
          activeLandmarks = landmarks ?? null;
          activeUserHand = userHand;
          break;
        }
      }

      setDetectedHand(activeUserHand);
      drawPreview(activeLandmarks);

      if (!activeLandmarks || activeLandmarks.length < 21) {
        setLiveFeatures(null);
        setLivePoints([]);
        setLiveOrientation(null);
        if (captureRef.current.active) {
          setStatus(`Capture en pause: montre ta main ${selectedHand}.`);
        }
        return;
      }

      const features = extractPoseFeatures(activeLandmarks as MappingLandmark[]);
      const frame = computePalmFrame(activeLandmarks as MappingLandmark[]);
      const orientation = computeOrientationMeta(frame);

      if (!features || !orientation) {
        setLiveFeatures(null);
        setLivePoints([]);
        setLiveOrientation(null);
        return;
      }

      const normalizedLandmarks = normalizePoints(features);
      setLiveFeatures(features);
      setLivePoints(normalizedLandmarks);
      setLiveOrientation(orientation);

      if (!captureRef.current.active) {
        if (!guidedRunActive && !poseAutoRunActive) {
          setStatus(activeUserHand === selectedHand ? 'Ready to capture' : `Main detectee: ${activeUserHand}`);
        }
        return;
      }

      const now = performance.now();
      const sampleStep = TRAINING_STEPS[captureRef.current.stepIndex];
      if (!sampleStep) {
        return;
      }
      const singleVisibleHandFallback = landmarksList.length === 1 && activeUserHand !== 'unknown';
      if (activeUserHand !== selectedHand && !singleVisibleHandFallback) {
        setStatus(`Capture en pause: utilise ta main ${selectedHand}.`);
        return;
      }
      if (activeUserHand !== selectedHand && singleVisibleHandFallback) {
        setStatus(`Capture ${sampleStep.title}: label ${activeUserHand}, capture continuee sur main visible unique.`);
      }

      const elapsed = clamp(now - captureRef.current.startedAt, 0, CAPTURE_DURATION_MS);
      setCaptureElapsedMs(elapsed);
      setCaptureProgress(Math.round((elapsed / CAPTURE_DURATION_MS) * 100));
      setStatus(`Capture ${sampleStep.title}: ${(elapsed / 1000).toFixed(1)} / ${(CAPTURE_DURATION_MS / 1000).toFixed(1)} s`);

      if (now - captureRef.current.lastSampleAt >= SAMPLE_INTERVAL_MS) {
        captureRef.current.lastSampleAt = now;
        captureRef.current.sampleCount += 1;
        captureBufferRef.current.push({
          features: features.map((value) => round(value, 6)),
          orientation,
        });
        setCaptureSamples(captureRef.current.sampleCount);
      }

      if (elapsed >= CAPTURE_DURATION_MS) {
        const frameCount = captureBufferRef.current.length;
        const resolvedTargets = onResolvePoseTargets ? onResolvePoseTargets(selectedHand, sampleStep.outputs) : null;
        const aggregatedRecord = aggregateBufferedFrames(captureBufferRef.current, sampleStep, selectedHand, resolvedTargets);
        captureBufferRef.current = [];
        if (aggregatedRecord) {
          const rawBefore = countRawStepSamples(dataset.samples, selectedHand, sampleStep.id);
          const trainableBefore = countTrainableStepSamples(dataset.samples, selectedHand, sampleStep.id);
          const trainableAfter = trainableBefore + (hasMotorTargets(aggregatedRecord) ? 1 : 0);
          emitTrainingDebug('capture_aggregated', {
            hand: selectedHand,
            stepId: sampleStep.id,
            stepTitle: sampleStep.title,
            frameCount,
            sampleId: aggregatedRecord.sampleId,
            rawBefore,
            rawAfter: rawBefore + 1,
            trainableBefore,
            trainableAfter,
            motorTargetCount: aggregatedRecord.motorTargetsDeg.length,
            vectorTargetCount: aggregatedRecord.vectorTargetsDeg.length,
            captureRepeat: captureRef.current.poseRepeat + 1,
            datasetSampleCount: dataset.samples.length + 1,
            capturedAt: aggregatedRecord.capturedAt,
          });
          // Only retire the previous pose once a new sample exists.
          const replace = captureRef.current.replaceExisting;
          setDataset((prev) => {
            const retained = replace
              ? prev.samples.filter((sample) => !(sample.hand === selectedHand && sample.stepId === sampleStep.id))
              : prev.samples;
            return { ...prev, updatedAt: aggregatedRecord.capturedAt, samples: [...retained, aggregatedRecord] };
          });
        } else {
          emitTrainingDebug('capture_aggregated_empty', {
            hand: selectedHand,
            stepId: sampleStep.id,
            stepTitle: sampleStep.title,
            frameCount,
          }, 'WARN');
        }
        finishCapture(captureRef.current.stepIndex, frameCount);
      }
    },
    [dataset.samples, drawPreview, emitTrainingDebug, finishCapture, guidedRunActive, onResolvePoseTargets, poseAutoRunActive, selectedHand]
  );

  useEffect(() => {
    processResultsRef.current = processResults;
  }, [processResults]);

  const startCamera = useCallback(async () => {
    if (runningRef.current || openingCamera.current) {
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      const message = 'Webcam API not available in this browser.';
      setStatus(message);
      onErrorRef.current?.(message);
      return;
    }

    const generation = ++cameraGeneration.current;
    const current = () => generation === cameraGeneration.current;
    openingCamera.current = true;
    setCameraPending(true);
    try {
      setStatus('Loading MediaPipe...');
      await loadScript(HANDS_CDN);
      if (!current()) return;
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

      handsRef.current = hands;
      hands.setOptions({
        maxNumHands: 2,
        modelComplexity: 1,
        minDetectionConfidence: 0.65,
        minTrackingConfidence: 0.6,
      });

      hands.onResults((results: MediaPipeResults) => {
        if (!current()) return;
        try {
          processResultsRef.current(results);
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          setStatus(`Tracking error: ${message}`);
        }
      });

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 960 },
          height: { ideal: 540 },
        },
        audio: false,
      });

      // A permission request can resolve after leaving the collection panel.
      if (!current()) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();
      if (!current()) return;

      runningRef.current = true;
      setRunning(true);
      setStatus('Tracking hand...');
      onEventRef.current?.(`AI hand training camera started for ${selectedHandRef.current}`);

      const loop = async () => {
        if (!current() || !runningRef.current) {
          return;
        }
        const localVideo = videoRef.current;
        const localHands = handsRef.current;
        if (localVideo && localHands && localVideo.readyState >= 2 && !pendingFrameRef.current) {
          pendingFrameRef.current = true;
          try {
            await localHands.send({ image: localVideo });
          } catch (error) {
            if (current()) {
              void stopCamera();
              setStatus(`Tracking error: ${error instanceof Error ? error.message : String(error)}`);
            }
            return;
          } finally {
            if (current()) pendingFrameRef.current = false;
          }
        }
        if (!current()) return;
        rafRef.current = window.requestAnimationFrame(() => {
          void loop();
        });
      };

      void loop();
    } catch (error) {
      if (!current()) return;
      void stopCamera();
      const message = error instanceof Error ? error.message : String(error);
      setStatus(`Failed: ${message}`);
      onErrorRef.current?.(message);
    } finally {
      if (current()) {
        openingCamera.current = false;
        setCameraPending(false);
      }
    }
  }, [stopCamera]);

  const startStepCapture = useCallback(
    async ({
      targetStepIndex = stepIndex,
      autoAdvance: nextAutoAdvance = autoAdvance,
      guidedRun: nextGuidedRun = false,
      autoRepeat: nextAutoRepeat = false,
      replaceExisting = nextGuidedRun,
      targetPoseCount,
    }: StartStepCaptureOptions = {}) => {
      if (!runningRef.current) {
        await startCamera();
        if (!runningRef.current) {
          return;
        }
      }

      clearGuidedTimeout();
      const activeStep = TRAINING_STEPS[targetStepIndex];
      if (!activeStep) {
        return;
      }

      await previewTrainingStep(activeStep, { setNoteOnError: true });
      setStepIndex(targetStepIndex);
      const existingRawCount = replaceExisting
        ? 0
        : countRawStepSamples(dataset.samples, selectedHand, activeStep.id);
      const existingPoseCount = replaceExisting
        ? 0
        : countTrainableStepSamples(dataset.samples, selectedHand, activeStep.id);
      const effectiveTargetCount = Math.max(
        existingPoseCount + 1,
        Number(
          targetPoseCount
          ?? (nextGuidedRun || nextAutoRepeat
            ? POSE_SAMPLE_TARGET
            : existingPoseCount + 1)
        )
      );
      emitTrainingDebug('capture_start', {
        hand: selectedHand,
        stepId: activeStep.id,
        stepTitle: activeStep.title,
        replaceExisting,
        guidedRun: nextGuidedRun,
        autoRepeat: nextAutoRepeat,
        autoAdvance: nextAutoAdvance,
        existingRawCount,
        existingTrainableCount: existingPoseCount,
        targetPoseCount: effectiveTargetCount,
        datasetSampleCount: dataset.samples.length,
      });

      captureRef.current = {
        active: true,
        stepIndex: targetStepIndex,
        replaceExisting,
        startedAt: performance.now(),
        lastSampleAt: 0,
        sampleCount: 0,
        autoAdvance: nextAutoAdvance,
        guidedRun: nextGuidedRun,
        autoRepeat: nextAutoRepeat,
        poseRepeat: existingPoseCount,
        poseTargetCount: effectiveTargetCount,
      };
      captureBufferRef.current = [];
      setCaptureActive(true);
      setGuidedRunActive(nextGuidedRun);
      setPoseAutoRunActive(nextAutoRepeat);
      setGuidedPaused(false);
      setCaptureProgress(0);
      setCaptureSamples(0);
      setCaptureElapsedMs(0);
      if (nextAutoRepeat) {
        const remainingSamples = Math.max(effectiveTargetCount - existingPoseCount, 0);
        setStatus(`Prise auto ${existingPoseCount + 1}/${POSE_SAMPLE_TARGET}: ${activeStep.title}`);
        setCaptureNote(`Prise auto active pour ${activeStep.title}. ${remainingSamples} prise(s) restante(s) jusqu a ${effectiveTargetCount}/${POSE_SAMPLE_TARGET}, sans pause.`);
      } else if (nextGuidedRun) {
        setStatus(`Capture 1/${POSE_SAMPLE_TARGET}: ${activeStep.title}`);
        setCaptureNote(`Sequence automatique. Pose cible: ${activeStep.title}. Tiens la pose ${CAPTURE_DURATION_SECONDS} seconde.`);
      } else {
        setStatus(`Capture ${existingPoseCount + 1}/${POSE_SAMPLE_TARGET}: ${activeStep.title}`);
        setCaptureNote(`Ajout d un echantillon pour ${activeStep.title}. Compteur actuel: ${existingPoseCount}/${POSE_SAMPLE_TARGET}. Tiens la pose ${CAPTURE_DURATION_SECONDS} seconde. ${activeStep.motionHint}`);
      }
      onEventRef.current?.(`Capture started: ${activeStep.id} for ${selectedHand}`);
    },
    [autoAdvance, clearGuidedTimeout, dataset.samples, emitTrainingDebug, previewTrainingStep, selectedHand, startCamera, stepIndex]
  );

  const startGuidedRun = useCallback(async () => {
    setStepIndex(0);
    setGuidedRunActive(true);
    setPoseAutoRunActive(false);
    setCaptureProgress(0);
    setCaptureSamples(0);
    setCaptureElapsedMs(0);
    setCaptureNote(`Sequence automatique. ${POSE_SAMPLE_TARGET} echantillons par pose (${CAPTURE_DURATION_SECONDS}s chacun). Premiere pose: ${TRAINING_STEPS[0].title}.`);
    await startStepCapture({ targetStepIndex: 0, autoAdvance: true, guidedRun: true, replaceExisting: true, targetPoseCount: POSE_SAMPLE_TARGET });
  }, [startStepCapture]);

  const startAutoPoseCapture = useCallback(async () => {
    const existingPoseCount = countTrainableStepSamples(dataset.samples, selectedHand, currentStep.id);
    if (existingPoseCount >= POSE_SAMPLE_TARGET) {
      setStatus(`Pose deja completee: ${currentStep.title}`);
      setCaptureNote(`${currentStep.title} a deja ${existingPoseCount}/${POSE_SAMPLE_TARGET} prises. Utilise Capture 1x pour en ajouter une manuellement.`);
      return;
    }
    setCaptureProgress(0);
    setCaptureSamples(0);
    setCaptureElapsedMs(0);
    await startStepCapture({ targetStepIndex: stepIndex, autoAdvance: false, guidedRun: false, autoRepeat: true, replaceExisting: false, targetPoseCount: POSE_SAMPLE_TARGET });
  }, [currentStep.id, currentStep.title, dataset.samples, selectedHand, startStepCapture, stepIndex]);

  const cancelGuidedRun = useCallback(() => {
    clearGuidedTimeout();
    captureRef.current.active = false;
    captureRef.current.guidedRun = false;
    captureRef.current.autoRepeat = false;
    captureBufferRef.current = [];
    setCaptureActive(false);
    setGuidedRunActive(false);
    setPoseAutoRunActive(false);
    setGuidedPaused(false);
    setCaptureProgress(0);
    setCaptureSamples(0);
    setCaptureElapsedMs(0);
    setStatus('Capture automatique arretee');
    setCaptureNote('Capture automatique interrompue.');
  }, [clearGuidedTimeout]);

  const resumeNextPose = useCallback(() => {
    if (!guidedPaused) return;
    setGuidedPaused(false);
    const nextStep = TRAINING_STEPS[stepIndex];
    if (!nextStep) {
      setGuidedRunActive(false);
      setStatus('Toutes les poses sont terminees.');
      setCaptureNote('Collecte terminee. Tu peux entrainer le modele.');
      return;
    }
    captureRef.current = {
      active: true,
      stepIndex: stepIndex,
      replaceExisting: true,
      startedAt: performance.now(),
      lastSampleAt: 0,
      sampleCount: 0,
      autoAdvance: true,
      guidedRun: true,
      autoRepeat: false,
      poseRepeat: 0,
      poseTargetCount: POSE_SAMPLE_TARGET,
    };
    captureBufferRef.current = [];
    setCaptureActive(true);
    setCaptureProgress(0);
    setCaptureSamples(0);
    setCaptureElapsedMs(0);
    setStatus(`Capture 1/${POSE_SAMPLE_TARGET}: ${nextStep.title}`);
    setCaptureNote(`Pose: ${nextStep.title}. Tiens la pose ${CAPTURE_DURATION_SECONDS} seconde. ${nextStep.motionHint}`);
    onEventRef.current?.(`Resumed: capture ${nextStep.id} for ${selectedHand}`);
  }, [guidedPaused, stepIndex, selectedHand]);

  const exportDataset = useCallback(() => {
    downloadJson(
      `ai-hand-training-dataset-${selectedHand}-${new Date().toISOString().replace(/:/g, '-')}.json`,
      dataset
    );
  }, [dataset, selectedHand]);

  const openDatasetImport = useCallback(() => {
    datasetImportInputRef.current?.click();
  }, []);

  const importDatasetFromFile = useCallback(
    async (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      event.target.value = '';
      if (!file || !datasetEditable || captureActive || guidedRunActive || guidedPaused || poseAutoRunActive) return;
      setImporting(true);
      try {
        const nextDataset = normalizeDatasetPayload(JSON.parse(await file.text()));
        if (dataset.samples.length && !window.confirm(
          `Remplacer les ${dataset.samples.length} échantillons des deux mains par les ${nextDataset.samples.length} du fichier ?`
        )) return;
        setDataset(nextDataset);
        setStepIndex(0);
        setDatasetStorageStatus(`Import du dataset: ${file.name}`);
        setCaptureNote(`Dataset importe: ${file.name} (${nextDataset.samples.length} echantillons). Sauvegarde disque en cours.`);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        setDatasetStorageStatus(`Erreur import dataset: ${message}`);
        onErrorRef.current?.(message);
      } finally {
        setImporting(false);
      }
    },
    [datasetEditable, captureActive, guidedRunActive, guidedPaused, poseAutoRunActive, dataset.samples.length]
  );

  const defaultPoseJson = useMemo(
    () => buildDefaultPoseJson(selectedHand, TRAINING_STEPS, onResolvePoseTargets),
    [onResolvePoseTargets, selectedHand]
  );

  const defaultPoseJsonText = useMemo(
    () => JSON.stringify(defaultPoseJson, null, 2),
    [defaultPoseJson]
  );

  const exportDefaultPoseJson = useCallback(() => {
    downloadJson(
      `ai-hand-training-default-poses-${selectedHand}-${new Date().toISOString().replace(/:/g, '-')}.json`,
      defaultPoseJson
    );
  }, [defaultPoseJson, selectedHand]);

  const loadTrainingSessions = useCallback(async () => {
    try {
      const response = await apiGet<MotorTrainingSessionsPayload>('/api/ml/motor-train/sessions');
      setTrainingSessions(normalizeTrainingSessions(response, selectedHand));
      setTrainingSessionsStatus(
        Array.isArray(response.sessions) && response.sessions.length > 0
          ? 'Sessions d entrainement chargees.'
          : 'Aucune session d entrainement pour cette main.'
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setTrainingSessionsStatus(`Erreur chargement sessions: ${message}`);
    }
  }, [selectedHand]);

  useEffect(() => {
    let canceled = false;

    const loadDataset = async () => {
      setDatasetLoaded(false);
      setDatasetIssue(null);
      setDatasetStorageStatus('Chargement du dataset...');
      try {
        const response = await apiGet<TrainingDatasetStoragePayload>('/api/ml/dataset');
        if (canceled) return;
        const initial = normalizeDatasetPayload(response.dataset);
        loadedDatasetRef.current = initial;
        let revision = response.revision;
        let pending: TrainingDataset | null = null;
        let saving = false;
        // Only one write in flight. Subsequent edits replace the waiting snapshot.
        // Submitted edits still finish when the user switches dashboard tabs.
        saveDatasetRef.current = async (next) => {
          pending = next;
          if (saving) return;
          saving = true;
          if (!canceled) {
            setDatasetIssue(null);
            setDatasetStorageStatus('Sauvegarde en cours…');
          }
          try {
            while (pending) {
              const snapshot: TrainingDataset = pending;
              pending = null;
              const result = await apiPost<TrainingDatasetStoragePayload>('/api/ml/dataset', {
                ...snapshot, base_revision: revision,
              });
              if (result.stale_ignored) {
                if (!canceled) {
                  setDatasetIssue('conflict');
                  setDatasetStorageStatus('Conflit de sauvegarde. Exportez vos modifications avant de recharger le fichier.');
                  emitTrainingDebug('dataset_save_stale_ignored', { sampleCount: snapshot.samples.length }, 'WARN');
                }
                return;
              }
              if (!result.ok || (revision && !result.revision)) throw new Error('Sauvegarde non confirmée.');
              revision = result.revision;
              if (!canceled && !pending) {
                setDatasetStorageStatus(result.saved_at
                  ? `Sauvegarde auto: ${new Date(result.saved_at).toLocaleTimeString('fr-FR')}`
                  : 'Sauvegarde auto OK');
                emitTrainingDebug('dataset_save_done', { sampleCount: snapshot.samples.length });
              }
            }
          } catch (error) {
            if (canceled) return;
            const message = error instanceof Error ? error.message : String(error);
            setDatasetIssue('save');
            setDatasetStorageStatus(`Erreur sauvegarde dataset: ${message}`);
            emitTrainingDebug('dataset_save_error', { message }, 'ERROR');
            onErrorRef.current?.(message);
          } finally {
            saving = false;
          }
        };
        setDataset(initial);
        setDatasetStoragePath(String(response.path ?? ''));
        setDatasetStorageStatus(response.exists
          ? 'Dataset charge depuis le dossier data.'
          : 'Nouveau dataset initialise dans le dossier data.');
        setDatasetLoaded(true);
        emitTrainingDebug('dataset_loaded', { exists: response.exists, sampleCount: initial.samples.length });
      } catch (error) {
        if (canceled) return;
        const message = error instanceof Error ? error.message : String(error);
        setDatasetIssue('load');
        setDatasetStorageStatus(`Erreur chargement dataset: ${message}`);
        emitTrainingDebug('dataset_load_error', { message }, 'ERROR');
        onErrorRef.current?.(message);
      }
    };

    void loadDataset();
    return () => {
      canceled = true;
      saveDatasetRef.current = null;
    };
  }, [datasetLoadAttempt, emitTrainingDebug]);

  useEffect(() => {
    void loadTrainingSessions();
  }, [loadTrainingSessions]);

  useEffect(() => {
    if (trainingSessions.length === 0) {
      setSelectedTrainingSessionId('');
      return;
    }
    const stillExists = trainingSessions.some((session) => session.sessionId === selectedTrainingSessionId);
    if (!stillExists) {
      setSelectedTrainingSessionId('');
    }
  }, [selectedTrainingSessionId, trainingSessions]);

  useEffect(() => {
    if (datasetLoaded && !datasetIssue && dataset !== loadedDatasetRef.current) {
      void saveDatasetRef.current?.(dataset);
    }
  }, [dataset, datasetLoaded, datasetIssue]);

  useEffect(() => {
    if (activePanelTab !== 'data') return;
    return () => { void stopCamera(); };
  }, [activePanelTab, stopCamera]);

  const filteredSamples = useMemo(
    () => dataset.samples.filter((sample) => sample.hand === selectedHand),
    [dataset.samples, selectedHand]
  );
  const validFilteredSamples = useMemo(
    () => filteredSamples.filter((sample) => TRAINING_STEP_ID_SET.has(sample.stepId)),
    [filteredSamples]
  );

  const motorTrainingSamples = useMemo(
    () => validFilteredSamples.filter((sample) => hasMotorTargets(sample)),
    [validFilteredSamples]
  );

  const stepCounts = useMemo(() => summarizeStepCounts(motorTrainingSamples), [motorTrainingSamples]);

  const completedStepCount = useMemo(
    () => TRAINING_STEPS.filter((step) => (stepCounts[step.id] ?? 0) >= POSE_SAMPLE_TARGET).length,
    [stepCounts]
  );

  const currentPoseTargets = useMemo(
    () => (onResolvePoseTargets ? onResolvePoseTargets(selectedHand, currentStep.outputs) : null),
    [currentStep.outputs, onResolvePoseTargets, selectedHand]
  );

  const generateEda = useCallback(async () => {
    if (motorTrainingSamples.length < 2) {
      setEdaStatus('Need at least 2 valid samples to generate EDA.');
      return;
    }

    setEdaBusy(true);
    setEdaStatus('Generating EDA...');
    try {
      const response = await apiPost<MotorEdaPayload>('/api/ml/motor-eda', {
        hand: selectedHand,
        samples: motorTrainingSamples.map((sample) => ({
          step_id: sample.stepId,
          features: sample.features,
          motor_targets_deg: sample.motorTargetsDeg,
        })),
      });
      setGeneratedEdaSummary(normalizeEdaSummary(response.eda ?? null));
      setEdaStatus(
        response.generated_at
          ? `EDA generated at ${new Date(response.generated_at).toLocaleTimeString('en-US')}.`
          : 'EDA generated.'
      );
      setActivePanelTab('eda');
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setEdaStatus(`EDA generation failed: ${message}`);
      onErrorRef.current?.(message);
    } finally {
      setEdaBusy(false);
    }
  }, [motorTrainingSamples, selectedHand]);

  const trainMotorModel = useCallback(async () => {
    if (motorTrainingSamples.length < 12) {
      setTrainingStatus('Need at least 12 valid samples to train motor models.');
      return;
    }

    setTrainingBusy(true);
    setTrainingHistory([]);
    setTrainingSummary(null);
    setLiveTrainingModels([]);
    setTrainingCompletedModels(0);
    setTrainingTotalModels(0);
    setTrainingStatus('Starting parallel backend benchmark (MLP, XGBoost, kNN, Ridge, PLS, Extra Trees)...');

    try {
      const response = await apiPost<MotorTrainingStatusPayload>('/api/ml/motor-train/start', {
        hand: selectedHand,
        epochs: 180,
        samples: motorTrainingSamples.map((sample) => ({
          step_id: sample.stepId,
          features: sample.features,
          motor_targets_deg: sample.motorTargetsDeg,
        })),
      });
      setTrainingJobId(String(response.job_id ?? ''));
      setTrainingStatus(response.message || 'Training started.');
      setLiveTrainingModels(normalizeTrainingModels(response.models));
      setTrainingCompletedModels(Number(response.completed_models ?? 0));
      setTrainingTotalModels(Number(response.total_models ?? 0));
      setActivePanelTab('training');
      onEventRef.current?.(`Backend motor training started for ${selectedHand}`);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setTrainingBusy(false);
      setTrainingStatus(`Training start failed: ${message}`);
      onErrorRef.current?.(message);
    }
  }, [motorTrainingSamples, selectedHand]);

  useEffect(() => {
    if (!trainingBusy) {
      return;
    }

    let canceled = false;
    const tick = async () => {
      try {
        const statusPayload = await apiGet<MotorTrainingStatusPayload>('/api/ml/motor-train/status');
        if (canceled) {
          return;
        }
        setTrainingHistory(
          normalizeTrainingHistory(statusPayload.history)
        );
        setTrainingStatus(statusPayload.message || statusPayload.status);
        setLiveTrainingModels(normalizeTrainingModels(statusPayload.models));
        setTrainingCompletedModels(Number(statusPayload.completed_models ?? 0));
        setTrainingTotalModels(Number(statusPayload.total_models ?? 0));
        if (statusPayload.status === 'done') {
          setTrainingBusy(false);
          setTrainingJobId(String(statusPayload.job_id ?? ''));
          setTrainingSummary(statusPayload.summary ? normalizeTrainingSummary(statusPayload.summary) : null);
          void loadTrainingSessions();
          return;
        }
        if (statusPayload.status === 'error') {
          setTrainingBusy(false);
          setTrainingSummary(null);
          return;
        }
        window.setTimeout(() => {
          void tick();
        }, 450);
      } catch (error) {
        if (canceled) {
          return;
        }
        const message = error instanceof Error ? error.message : String(error);
        setTrainingStatus(`Training polling delayed: ${message}`);
        window.setTimeout(() => {
          void tick();
        }, 900);
      }
    };

    void tick();
    return () => {
      canceled = true;
    };
  }, [loadTrainingSessions, trainingBusy]);

  const coverage = useMemo(() => buildCoverage(validFilteredSamples), [validFilteredSamples]);
  const activeTrainingSession = useMemo(
    () => trainingSessions.find((session) => session.sessionId === selectedTrainingSessionId) ?? null,
    [selectedTrainingSessionId, trainingSessions]
  );
  const displayedTrainingSummary = activeTrainingSession?.summary ?? trainingSummary;
  const displayedTrainingModels = activeTrainingSession?.summary?.candidates
    ?? (trainingBusy && liveTrainingModels.length > 0 ? liveTrainingModels : (trainingSummary?.candidates ?? []));
  const displayedEdaSummary = activeTrainingSession?.summary?.eda ?? generatedEdaSummary ?? trainingSummary?.eda ?? null;
  const poseEdaRows = useMemo(
    () => buildPoseEdaRows(motorTrainingSamples, TRAINING_STEPS),
    [motorTrainingSamples]
  );
  const poseOverlapRisks = useMemo(
    () => buildPoseOverlapRisks(poseEdaRows, TRAINING_STEPS, motorTrainingSamples),
    [motorTrainingSamples, poseEdaRows]
  );
  const poseMetricDotChart = useMemo(
    () => buildPoseMetricDotChart(poseEdaRows, 640),
    [poseEdaRows]
  );
  const poseSeparationDotChart = useMemo(
    () => buildPoseSeparationDotChart(poseEdaRows, 640),
    [poseEdaRows]
  );
  const overlapPairDotChart = useMemo(
    () => buildOverlapPairDotChart(poseOverlapRisks, 640),
    [poseOverlapRisks]
  );

  const expectedHandOk = detectedHand === selectedHand;
  const trainingReady = completedStepCount === TRAINING_STEPS.length;
  const liveLossChart = useMemo(
    () => buildChartSeries(
      trainingHistory,
      [
        { key: 'loss', label: 'train loss', color: '#0f766e' },
        { key: 'valLoss', label: 'val loss', color: '#ea580c' },
      ],
      320,
      160
    ),
    [trainingHistory]
  );
  const liveMetricChart = useMemo(
    () => buildChartSeries(
      trainingHistory,
      [
        { key: 'trainMae', label: 'train MAE', color: '#0f766e' },
        { key: 'valMae', label: 'val MAE', color: '#14b8a6', dash: '6 4' },
        { key: 'trainRmse', label: 'train RMSE', color: '#ea580c' },
        { key: 'valRmse', label: 'val RMSE', color: '#f59e0b', dash: '6 4' },
      ],
      320,
      160
    ),
    [trainingHistory]
  );
  const liveLeaderboardChart = useMemo(
    () => buildLiveLeaderboardBars(liveTrainingModels, 520, 224),
    [liveTrainingModels]
  );
  const overallTrainingProgress = useMemo(() => {
    const expectedModels = Math.max(trainingTotalModels, liveTrainingModels.length);
    if (expectedModels <= 0) {
      return 0;
    }
    const accumulated = liveTrainingModels.reduce((sum, candidate) => sum + candidateProgressRatio(candidate), 0);
    return clamp(accumulated / expectedModels, 0, 1);
  }, [liveTrainingModels, trainingTotalModels]);
  const overallTrainingProgressPercent = round(overallTrainingProgress * 100, 1);
  const comparisonChart = useMemo(
    () => buildComparisonBars(displayedTrainingModels, 520, 210),
    [displayedTrainingModels]
  );
  const augmentationBeforeScatter = useMemo(
    () => buildPcaScatterChart(displayedEdaSummary?.before ?? null, TRAINING_STEPS, 760, 300),
    [displayedEdaSummary]
  );
  const augmentationAfterScatter = useMemo(
    () => buildPcaScatterChart(displayedEdaSummary?.after ?? null, TRAINING_STEPS, 760, 300),
    [displayedEdaSummary]
  );
  const automationActive = guidedRunActive || poseAutoRunActive;
  const cameraOverlayTitle = captureActive
    ? `Maintiens: ${currentStep.title}`
    : guidedRunActive
      ? `Prepare: ${currentStep.title}`
      : poseAutoRunActive
        ? `Prise auto: ${currentStep.title}`
        : `Pose: ${currentStep.title}`;
  const cameraOverlayBody = expectedHandOk
    ? currentStep.hint
    : `Montre ta main ${selectedHand}. ${currentStep.hint}`;
  const cameraOverlayMeta = captureActive
    ? `${(captureElapsedMs / 1000).toFixed(1)} / ${(CAPTURE_DURATION_MS / 1000).toFixed(1)} s`
    : guidedRunActive
      ? 'sequence automatique'
      : poseAutoRunActive
        ? `${CAPTURE_DURATION_SECONDS}s par prise, sans pause`
        : 'pret a capturer';

  const currentPoseCount = Number(stepCounts[currentStep.id] ?? 0);
  const poseRepeatDisplay = captureActive && captureRef.current.stepIndex === stepIndex
    ? Math.max(1, captureRef.current.poseRepeat + 1)
    : currentPoseCount;
  const currentPoseRemaining = clamp(POSE_SAMPLE_TARGET - poseRepeatDisplay, 0, POSE_SAMPLE_TARGET);

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <input
        ref={datasetImportInputRef}
        type="file"
        accept=".json,application/json"
        style={{ display: 'none' }}
        onChange={importDatasetFromFile}
      />

      <div className="training-toolbar">
        <div className="training-hand-switch">
          <button type="button" className={selectedHand === 'left' ? 'active' : 'secondary'} onClick={() => { cancelGuidedRun(); setSelectedHand('left'); }}>Left</button>
          <button type="button" className={selectedHand === 'right' ? 'active' : 'secondary'} onClick={() => { cancelGuidedRun(); setSelectedHand('right'); }}>Right</button>
        </div>
        <label className="training-session-select">
          <span>Session</span>
          <select value={selectedTrainingSessionId} onChange={(event) => setSelectedTrainingSessionId(event.target.value)}>
            <option value="">Current / live state</option>
            {trainingSessions.map((session) => (
              <option key={session.sessionId} value={session.sessionId}>
                {new Date(session.createdAt).toLocaleString('en-US')} · {session.sampleCount} samples
              </option>
            ))}
          </select>
        </label>
        <div className="training-tabs">
          <button type="button" className={activePanelTab === 'data' ? 'active' : 'secondary'} onClick={() => setActivePanelTab('data')}>Data Collection</button>
          <button type="button" className={activePanelTab === 'eda' ? 'active' : 'secondary'} onClick={() => setActivePanelTab('eda')}>EDA</button>
          <button type="button" className={activePanelTab === 'training' ? 'active' : 'secondary'} onClick={() => setActivePanelTab('training')}>Training</button>
        </div>
      </div>

      {activePanelTab === 'data' && (
        <>
      {/* ── Header: hand switch + status + camera ──────────────── */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <div className="row compact">
          <span className={`pill ${running ? 'ok' : 'warn'}`}>{running ? 'Camera ON' : 'Camera OFF'}</span>
          <span className={`pill ${expectedHandOk ? 'ok' : 'warn'}`}>{expectedHandOk ? `${selectedHand} detected` : `${detectedHand}`}</span>
          <span className="pill neutral">{completedStepCount}/{TRAINING_STEPS.length} poses</span>
        </div>
        <div className="row compact">
          <button type="button" className={running || cameraPending ? 'danger' : undefined} style={{ minHeight: 32, fontSize: '0.78rem' }} onClick={() => { if (running || cameraPending) { void stopCamera(); } else { void startCamera(); } }}>
            {running ? 'Stop Camera' : cameraPending ? 'Cancel Camera' : 'Start Camera'}
          </button>
          <label className="checkbox-row" style={{ fontSize: '0.74rem' }}>
            <input type="checkbox" checked={mirror} onChange={(event) => setMirror(event.target.checked)} />
            Mirror
          </label>
        </div>
      </div>

      <div className="teleop-stage">
        <div className="teleop-video-wrap">
          <video ref={videoRef} className="teleop-video-hidden" muted playsInline />
          <canvas ref={canvasRef} className="teleop-canvas" width={960} height={540} />
          <div className="training-camera-sample-overlay" aria-live="polite">
            <span>Samples</span>
            <strong>{poseRepeatDisplay}/{POSE_SAMPLE_TARGET}</strong>
            <em>{currentPoseRemaining === 0 ? 'pose complete' : `${currentPoseRemaining} left`}</em>
          </div>
          <div className="training-camera-overlay">
            <strong>{cameraOverlayTitle}</strong>
            <span>{cameraOverlayBody}</span>
            <em>{cameraOverlayMeta}</em>
          </div>
        </div>

        <div className="teleop-meta">
          <div style={{ border: '1px solid var(--line)', borderRadius: 'var(--radius)', padding: 14, background: 'var(--bg)', display: 'grid', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong style={{ fontSize: '0.88rem' }}>Pose {stepIndex + 1}/{TRAINING_STEPS.length}</strong>
              <span className={`pill ${currentPoseCount >= POSE_SAMPLE_TARGET ? 'ok' : 'neutral'}`}>{currentPoseCount}/{POSE_SAMPLE_TARGET}</span>
            </div>
            <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>{currentStep.title}</div>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>{currentStep.hint}</div>

            {captureActive && (
              <div style={{ display: 'grid', gap: 4, marginTop: 4 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', fontFamily: "'JetBrains Mono', monospace", color: 'var(--text-secondary)' }}>
                  <span>Take {poseRepeatDisplay}/{POSE_SAMPLE_TARGET}</span>
                  <span>{(captureElapsedMs / 1000).toFixed(1)}s / {(CAPTURE_DURATION_MS / 1000).toFixed(1)}s</span>
                </div>
                <div className="training-progress-bar"><span style={{ width: `${captureProgress}%` }} /></div>
              </div>
            )}

            {guidedPaused && (
              <div style={{ padding: '8px 10px', borderRadius: 'var(--radius-sm)', background: 'var(--ok-soft)', border: '1px solid rgba(22,163,74,0.2)', fontSize: '0.78rem', color: 'var(--ok)', fontWeight: 600 }}>
                Pose complete - {POSE_SAMPLE_TARGET}/{POSE_SAMPLE_TARGET} takes
              </div>
            )}

            {!captureActive && !guidedPaused && currentPoseRemaining > 0 && (
              <div style={{ fontSize: '0.74rem', color: 'var(--muted)', fontFamily: "'JetBrains Mono', monospace" }}>
                {currentPoseRemaining} take{currentPoseRemaining > 1 ? 's' : ''} left
              </div>
            )}

            {!guidedRunActive && !guidedPaused && (
              <div className="row compact" style={{ marginTop: 4 }}>
                {!poseAutoRunActive && (
                  <>
                    <button type="button" onClick={() => void startStepCapture({ replaceExisting: false, targetPoseCount: currentPoseCount + 1 })} disabled={!datasetEditable || captureActive || automationActive || !running}>
                      Capture x1
                    </button>
                    <button type="button" className="secondary" onClick={() => void startAutoPoseCapture()} disabled={!datasetEditable || captureActive || automationActive || !running}>
                      Auto Capture x10 (1s)
                    </button>
                  </>
                )}
                {poseAutoRunActive && (
                  <button type="button" className="danger" onClick={cancelGuidedRun}>
                    Stop Auto Capture
                  </button>
                )}
              </div>
            )}
          </div>
          <div className="inline-note">{captureNote}</div>
        </div>
      </div>

      {/* ── Main action bar ─────────────────────────────────── */}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center', padding: '10px 14px', border: '1px solid var(--line)', borderRadius: 'var(--radius)', background: 'var(--card)' }}>
        {!guidedRunActive && !guidedPaused && !poseAutoRunActive && (
          <button type="button" onClick={() => void startGuidedRun()} disabled={!datasetEditable || captureActive || automationActive || !running}>Auto Collect All Poses</button>
        )}
        {guidedPaused && (
          <button type="button" onClick={resumeNextPose} disabled={!datasetEditable}>Next Pose</button>
        )}
        {(guidedRunActive || guidedPaused) && (
          <button type="button" className="danger" onClick={cancelGuidedRun}>Stop</button>
        )}
        {!guidedRunActive && !guidedPaused && !poseAutoRunActive && (
          <>
            <button type="button" className="secondary" onClick={() => selectTrainingStep(Math.max(0, stepIndex - 1))} disabled={automationActive || stepIndex <= 0}>Previous</button>
            <button type="button" className="secondary" onClick={() => selectTrainingStep(Math.min(TRAINING_STEPS.length - 1, stepIndex + 1))} disabled={automationActive || stepIndex >= TRAINING_STEPS.length - 1}>Next</button>
          </>
        )}
        <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
          <button type="button" className="secondary" style={{ fontSize: '0.72rem', minHeight: 30 }} onClick={() => { if (onPreviewPose) { void onPreviewPose(selectedHand, currentStep.outputs); } }} disabled={automationActive || !connected || !onPreviewPose}>Preview on Hand</button>
          <button type="button" className="secondary" style={{ fontSize: '0.72rem', minHeight: 30 }} onClick={() => setDataset((prev) => ({ ...prev, updatedAt: new Date().toISOString(), samples: prev.samples.filter((sample) => !(sample.hand === selectedHand && sample.stepId === currentStep.id)) }))} disabled={!datasetEditable || captureActive || automationActive || currentPoseCount === 0}>Clear Pose</button>
        </div>
      </div>

      {/* ── Pose grid ───────────────────────────────────────── */}
      <div className="training-step-grid">
        {TRAINING_STEPS.map((step, index) => {
          const count = stepCounts[step.id] ?? 0;
          const isActive = index === stepIndex;
          const isDone = count >= POSE_SAMPLE_TARGET;
          return (
            <button key={step.id} type="button" className={`training-step-btn ${isActive ? 'active' : ''} ${isDone ? 'done' : ''}`} onClick={() => selectTrainingStep(index)} disabled={automationActive}>
              <strong>{step.title}</strong>
              <span>{count}/{POSE_SAMPLE_TARGET}</span>
            </button>
          );
        })}
      </div>
      <div className="training-section-card">
        <div className="row">
          <button type="button" className="secondary" onClick={exportDataset} disabled={dataset.samples.length === 0}>Export Dataset</button>
          <button type="button" className="secondary" onClick={openDatasetImport} disabled={!datasetEditable || captureActive || automationActive || guidedPaused}>Import Dataset</button>
          <button type="button" className="secondary" onClick={exportDefaultPoseJson}>Export Pose Targets</button>
          <button type="button" className="danger" onClick={() => setDataset((prev) => ({ ...prev, updatedAt: new Date().toISOString(), samples: prev.samples.filter((sample) => sample.hand !== selectedHand) }))} disabled={!datasetEditable || captureActive || automationActive || filteredSamples.length === 0}>Clear All ({selectedHand})</button>
        </div>
        <div className={`inline-note ${trainingReady ? 'ok-note' : 'warn-note'}`}>
          {trainingReady ? 'Dataset complete - ready for training.' : `${TRAINING_STEPS.length - completedStepCount} pose(s) still missing.`}
        </div>
        <div className="inline-note" role={datasetIssue ? 'alert' : 'status'}>{datasetStorageStatus}</div>
        {datasetIssue === 'load' && <button type="button" onClick={() => setDatasetLoadAttempt((n) => n + 1)}>Retry Load</button>}
        {datasetIssue === 'save' && <button type="button" onClick={() => setDatasetIssue(null)}>Retry Save</button>}
        {datasetIssue === 'conflict' && <button type="button" disabled={captureActive || automationActive}
          onClick={() => {
            if (window.confirm('Abandonner les modifications locales et recharger le dataset sur disque ?')) {
              setDatasetLoadAttempt((n) => n + 1);
            }
          }}>Reload Dataset</button>}
        {datasetStoragePath && <div className="inline-note">Dataset file: {datasetStoragePath}</div>}
      </div>
        </>
      )}

      {activePanelTab === 'eda' && (
        <section className="training-section-card">
          <div className="row">
            <button type="button" onClick={() => void generateEda()} disabled={edaBusy || motorTrainingSamples.length < 2}>Generate EDA</button>
            <button type="button" className="secondary" onClick={() => setGeneratedEdaSummary(null)} disabled={edaBusy || !generatedEdaSummary}>Clear Current EDA</button>
          </div>
          <div className="inline-note">{edaStatus}</div>
          <div className="inline-note">{trainingSessionsStatus}</div>

          <div className="training-eda-grid">
            <div className="training-loss-card">
              <div className="training-loss-head"><strong>EDA Overview</strong><span>{motorTrainingSamples.length} valid samples</span></div>
              <div className="training-prediction-grid">
                <div className="prediction-card"><strong>Completed Poses</strong><span>{completedStepCount}/{TRAINING_STEPS.length}</span></div>
                <div className="prediction-card"><strong>Samples / Pose</strong><span>{completedStepCount > 0 ? round(motorTrainingSamples.length / Math.max(1, completedStepCount), 2) : 0}</span></div>
                <div className="prediction-card"><strong>Yaw Coverage</strong><span>{coverage ? `${coverage.yawDeg.toFixed(1)} deg` : 'n/a'}</span></div>
                <div className="prediction-card"><strong>Roll Coverage</strong><span>{coverage ? `${coverage.rollDeg.toFixed(1)} deg` : 'n/a'}</span></div>
              </div>
            </div>

            <div className="training-loss-card">
              <div className="training-loss-head"><strong>Risky Pose Pairs</strong><span>smaller score = more overlap</span></div>
              {overlapPairDotChart ? (
                <div className="training-eda-plot-wrap">
                  <div className="training-chart-scroll">
                    <svg
                      className="training-eda-plot wide"
                      viewBox={`0 0 ${overlapPairDotChart.width} ${overlapPairDotChart.height}`}
                      preserveAspectRatio="xMinYMin meet"
                      role="img"
                      aria-label="Risky pose pairs"
                    >
                      {overlapPairDotChart.thresholdXs.map((threshold) => (
                        <line
                          key={`overlap-threshold-${threshold.value}`}
                          x1={threshold.x}
                          y1={8}
                          x2={threshold.x}
                          y2={overlapPairDotChart.baselineY}
                          stroke={threshold.value === 1 ? '#dc2626' : '#ea580c'}
                          strokeDasharray="6 6"
                          strokeWidth="1.4"
                        />
                      ))}
                      {overlapPairDotChart.ticks.map((tick) => (
                        <g key={`overlap-tick-${tick.value}`}>
                          <line x1={tick.x} y1={overlapPairDotChart.baselineY} x2={tick.x} y2={overlapPairDotChart.baselineY + 4} stroke="rgba(15, 23, 42, 0.35)" strokeWidth="1" />
                          <text x={tick.x} y={overlapPairDotChart.baselineY + 16} textAnchor="middle" className="training-eda-axis">{tick.value.toFixed(2)}</text>
                        </g>
                      ))}
                      {overlapPairDotChart.rows.map((row) => (
                        <g key={row.key}>
                          <line x1={320} y1={row.y} x2={row.x} y2={row.y} stroke="rgba(15, 23, 42, 0.12)" strokeWidth="1.2" />
                          <circle cx={row.x} cy={row.y} r={6} fill={row.color}>
                            <title>{`${row.label}\nOverlap score: ${row.overlapScore.toFixed(3)}\nCentroid distance: ${row.centroidDistance.toFixed(3)}`}</title>
                          </circle>
                          <text x={308} y={row.y + 4} textAnchor="end" className="training-eda-label">{row.label}</text>
                          <text x={Math.min(overlapPairDotChart.width - 16, row.x + 10)} y={row.y + 4} className="training-eda-meta">{row.overlapScore.toFixed(2)} | d {row.centroidDistance.toFixed(2)}</text>
                        </g>
                      ))}
                    </svg>
                  </div>
                  <div className="training-loss-legend">
                    <span>score &lt; 1: high overlap</span>
                    <span>score 1-2: borderline</span>
                    <span>score &gt; 2: separable</span>
                  </div>
                </div>
              ) : (
                <div className="inline-note">Not enough data yet to estimate overlap risks.</div>
              )}
            </div>
          </div>

          {(poseMetricDotChart || poseSeparationDotChart) && (
            <div className="training-chart-grid">
              {poseMetricDotChart && (
                <div className="training-loss-card">
                  <div className="training-loss-head"><strong>Spread vs Nearest Pose</strong><span>one row per pose</span></div>
                  <div className="training-eda-plot-wrap">
                    <div className="training-chart-scroll">
                      <svg className="training-eda-plot wide" viewBox={`0 0 ${poseMetricDotChart.width} ${poseMetricDotChart.height}`} preserveAspectRatio="xMinYMin meet" role="img" aria-label="Spread and nearest pose distance">
                        {poseMetricDotChart.ticks.map((tick) => (
                          <g key={`metric-tick-${tick.value}`}>
                            <line x1={tick.x} y1={poseMetricDotChart.baselineY} x2={tick.x} y2={poseMetricDotChart.baselineY + 4} stroke="rgba(15, 23, 42, 0.35)" strokeWidth="1" />
                            <text x={tick.x} y={poseMetricDotChart.baselineY + 16} textAnchor="middle" className="training-eda-axis">{tick.value.toFixed(2)}</text>
                          </g>
                        ))}
                        {poseMetricDotChart.rows.map((row) => (
                          <g key={row.key}>
                            <line x1={row.withinX} y1={row.y} x2={row.nearestX} y2={row.y} stroke={row.color} strokeWidth="2.2" strokeOpacity="0.34" />
                            <circle cx={row.withinX} cy={row.y} r={5.2} fill="#dc2626"><title>{`${row.label}\nWithin spread: ${row.withinSpread.toFixed(3)}`}</title></circle>
                            <circle cx={row.nearestX} cy={row.y} r={5.2} fill="#2563eb"><title>{`${row.label}\nNearest pose distance: ${row.nearestDistance.toFixed(3)}\nSeparation score: ${row.separationScore.toFixed(3)}`}</title></circle>
                            <text x={228} y={row.y + 4} textAnchor="end" className="training-eda-label">{row.label}</text>
                            <text x={Math.min(poseMetricDotChart.width - 16, Math.max(row.withinX, row.nearestX) + 10)} y={row.y + 4} className="training-eda-meta">sep {row.separationScore.toFixed(2)}</text>
                          </g>
                        ))}
                      </svg>
                    </div>
                    <div className="training-loss-legend">
                      <span><i className="training-eda-dot within" /> within spread</span>
                      <span><i className="training-eda-dot nearest" /> nearest pose distance</span>
                    </div>
                  </div>
                </div>
              )}

              {poseSeparationDotChart && (
                <div className="training-loss-card">
                  <div className="training-loss-head"><strong>Separation Score</strong><span>red = overlap, orange = borderline, green = stable</span></div>
                  <div className="training-eda-plot-wrap">
                    <div className="training-chart-scroll">
                      <svg className="training-eda-plot wide" viewBox={`0 0 ${poseSeparationDotChart.width} ${poseSeparationDotChart.height}`} preserveAspectRatio="xMinYMin meet" role="img" aria-label="Pose separation score">
                        {poseSeparationDotChart.thresholdXs.map((threshold) => (
                          <line key={`pose-threshold-${threshold.value}`} x1={threshold.x} y1={8} x2={threshold.x} y2={poseSeparationDotChart.baselineY} stroke={threshold.value === 1 ? '#dc2626' : '#ea580c'} strokeDasharray="6 6" strokeWidth="1.4" />
                        ))}
                        {poseSeparationDotChart.ticks.map((tick) => (
                          <g key={`separation-tick-${tick.value}`}>
                            <line x1={tick.x} y1={poseSeparationDotChart.baselineY} x2={tick.x} y2={poseSeparationDotChart.baselineY + 4} stroke="rgba(15, 23, 42, 0.35)" strokeWidth="1" />
                            <text x={tick.x} y={poseSeparationDotChart.baselineY + 16} textAnchor="middle" className="training-eda-axis">{tick.value.toFixed(2)}</text>
                          </g>
                        ))}
                        {poseSeparationDotChart.rows.map((row) => (
                          <g key={row.key}>
                            <line x1={240} y1={row.y} x2={row.x} y2={row.y} stroke="rgba(15, 23, 42, 0.12)" strokeWidth="1.2" />
                            <circle cx={row.x} cy={row.y} r={6} fill={row.color}><title>{`${row.label}\nSeparation score: ${row.separationScore.toFixed(3)}\nSamples: ${row.count}`}</title></circle>
                            <text x={228} y={row.y + 4} textAnchor="end" className="training-eda-label">{row.label}</text>
                            <text x={Math.min(poseSeparationDotChart.width - 16, row.x + 10)} y={row.y + 4} className="training-eda-meta">{row.separationScore.toFixed(2)} | {row.count} samples</text>
                          </g>
                        ))}
                      </svg>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {displayedEdaSummary && (
            <>
              <div className="training-chart-grid">
                  <div className="training-loss-card">
                    <div className="training-loss-head"><strong>Before Augmentation</strong><span>PCA snapshot</span></div>
                    <div className="training-prediction-grid">
                      <div className="prediction-card"><strong>Samples</strong><span>{displayedEdaSummary.before?.sampleCount ?? 0}</span></div>
                      <div className="prediction-card"><strong>1-NN Pose</strong><span>{displayedEdaSummary.before ? `${(displayedEdaSummary.before.nearestNeighborPoseAccuracy * 100).toFixed(1)}%` : 'n/a'}</span></div>
                      <div className="prediction-card"><strong>Mean Spread</strong><span>{displayedEdaSummary.before?.meanWithinSpread.toFixed(4) ?? 'n/a'}</span></div>
                      <div className="prediction-card"><strong>Mean Separation</strong><span>{displayedEdaSummary.before?.meanSeparationScore.toFixed(4) ?? 'n/a'}</span></div>
                    </div>
                    {augmentationBeforeScatter && (
                      <div className="training-chart-scroll">
                        <svg className="training-eda-plot wide" viewBox={`0 0 ${augmentationBeforeScatter.width} ${augmentationBeforeScatter.height}`} preserveAspectRatio="xMinYMin meet" role="img" aria-label="PCA before augmentation">
                          <line x1={Math.min(augmentationBeforeScatter.width - 18, Math.max(26, augmentationBeforeScatter.axis.midX))} y1="12" x2={Math.min(augmentationBeforeScatter.width - 18, Math.max(26, augmentationBeforeScatter.axis.midX))} y2={augmentationBeforeScatter.height - 18} stroke="rgba(15,23,42,0.12)" strokeWidth="1" />
                          <line x1="26" y1={Math.min(augmentationBeforeScatter.height - 18, Math.max(16, augmentationBeforeScatter.axis.midY))} x2={augmentationBeforeScatter.width - 18} y2={Math.min(augmentationBeforeScatter.height - 18, Math.max(16, augmentationBeforeScatter.axis.midY))} stroke="rgba(15,23,42,0.12)" strokeWidth="1" />
                          {augmentationBeforeScatter.points.map((point) => (
                            <circle key={point.key} cx={point.cx} cy={point.cy} r={point.radius} fill={point.color} fillOpacity={point.opacity}>
                              <title>{`${point.key}\nPC1: ${point.cx}\nPC2: ${point.cy}`}</title>
                            </circle>
                          ))}
                        </svg>
                      </div>
                    )}
                    <div className="training-loss-legend">
                      <span>PC1 {(displayedEdaSummary.before?.pca.explainedVarianceRatio[0] ?? 0).toFixed(2)}</span>
                      <span>PC2 {(displayedEdaSummary.before?.pca.explainedVarianceRatio[1] ?? 0).toFixed(2)}</span>
                    </div>
                  </div>

                  <div className="training-loss-card">
                    <div className="training-loss-head"><strong>After Augmentation</strong><span>augmented cloud</span></div>
                    <div className="training-prediction-grid">
                      <div className="prediction-card"><strong>Samples</strong><span>{displayedEdaSummary.after?.sampleCount ?? 0}</span></div>
                      <div className="prediction-card"><strong>Multiplier</strong><span>{displayedEdaSummary.augmentationPreview?.sampleMultiplier?.toFixed(2) ?? 'n/a'}x</span></div>
                      <div className="prediction-card"><strong>Spread Ratio</strong><span>{displayedEdaSummary.augmentationPreview?.meanSpreadRatio?.toFixed(4) ?? 'n/a'}</span></div>
                      <div className="prediction-card"><strong>Delta Separation</strong><span>{displayedEdaSummary.augmentationPreview?.meanSeparationDelta?.toFixed(4) ?? 'n/a'}</span></div>
                    </div>
                    {augmentationAfterScatter && (
                      <div className="training-chart-scroll">
                        <svg className="training-eda-plot wide" viewBox={`0 0 ${augmentationAfterScatter.width} ${augmentationAfterScatter.height}`} preserveAspectRatio="xMinYMin meet" role="img" aria-label="PCA after augmentation">
                          <line x1={Math.min(augmentationAfterScatter.width - 18, Math.max(26, augmentationAfterScatter.axis.midX))} y1="12" x2={Math.min(augmentationAfterScatter.width - 18, Math.max(26, augmentationAfterScatter.axis.midX))} y2={augmentationAfterScatter.height - 18} stroke="rgba(15,23,42,0.12)" strokeWidth="1" />
                          <line x1="26" y1={Math.min(augmentationAfterScatter.height - 18, Math.max(16, augmentationAfterScatter.axis.midY))} x2={augmentationAfterScatter.width - 18} y2={Math.min(augmentationAfterScatter.height - 18, Math.max(16, augmentationAfterScatter.axis.midY))} stroke="rgba(15,23,42,0.12)" strokeWidth="1" />
                          {augmentationAfterScatter.points.map((point) => (
                            <circle key={point.key} cx={point.cx} cy={point.cy} r={point.radius} fill={point.color} fillOpacity={point.opacity}>
                              <title>{`${point.key}\nPC1: ${point.cx}\nPC2: ${point.cy}`}</title>
                            </circle>
                          ))}
                        </svg>
                      </div>
                    )}
                    <div className="training-loss-legend">
                      <span>dark points: original</span>
                      <span>light points: augmented</span>
                    </div>
                  </div>
              </div>
            </>
          )}
        </section>
      )}

      {activePanelTab === 'training' && (
        <section className="training-section-card">
          <div className="row">
            <button type="button" onClick={() => void trainMotorModel()} disabled={trainingBusy || !trainingReady}>Train Models</button>
            <button type="button" className="secondary" onClick={() => setSelectedTrainingSessionId('')} disabled={!selectedTrainingSessionId}>Back to Live State</button>
          </div>
          <div className={`inline-note ${trainingReady ? 'ok-note' : 'warn-note'}`}>
            {trainingReady ? 'Dataset complete - ready to train.' : `${TRAINING_STEPS.length - completedStepCount} pose(s) still missing before a full run.`}
          </div>
          <div className="inline-note">{trainingStatus}</div>
          {trainingJobId && <div className="inline-note">Job: {trainingJobId}</div>}
          <div className="inline-note">{activeTrainingSession ? `Loaded session: ${new Date(activeTrainingSession.createdAt).toLocaleString('en-US')} · ${activeTrainingSession.sampleCount} samples` : 'Showing current live state.'}</div>
          {trainingBusy && (
            <div className="training-loss-card">
              <div className="training-progress-meta">
                <strong>Overall Training Progress</strong>
                <span>
                  {trainingTotalModels > 0 ? `${trainingCompletedModels}/${trainingTotalModels} models completed` : `${liveTrainingModels.length} models tracked`}
                  {' · '}
                  {overallTrainingProgressPercent.toFixed(1)}%
                </span>
              </div>
              <div className="training-progress-bar">
                <span style={{ width: `${overallTrainingProgressPercent}%` }} />
              </div>
            </div>
          )}

          {displayedTrainingSummary && (
            <div className="training-prediction-grid">
              <div className="prediction-card"><strong>Best Model</strong><span>{displayedTrainingSummary.modelLabel || 'n/a'}</span></div>
              <div className="prediction-card"><strong>Validation MAE</strong><span>{displayedTrainingSummary.valMae !== null ? `${displayedTrainingSummary.valMae.toFixed(4)} deg` : 'n/a'}</span></div>
              <div className="prediction-card"><strong>Validation RMSE</strong><span>{displayedTrainingSummary.valRmse !== null ? `${displayedTrainingSummary.valRmse.toFixed(4)} deg` : 'n/a'}</span></div>
              <div className="prediction-card"><strong>Test MAE</strong><span>{displayedTrainingSummary.testMae !== null ? `${displayedTrainingSummary.testMae.toFixed(4)} deg` : 'n/a'}</span></div>
              <div className="prediction-card"><strong>Test RMSE</strong><span>{displayedTrainingSummary.testRmse !== null ? `${displayedTrainingSummary.testRmse.toFixed(4)} deg` : 'n/a'}</span></div>
              <div className="prediction-card"><strong>Validation Strategy</strong><span>{displayedTrainingSummary.validationStrategy || 'n/a'}</span></div>
            </div>
          )}

          {trainingBusy && liveLeaderboardChart && (
            <div className="training-loss-card">
              <div className="training-loss-head"><strong>Live Model Leaderboard</strong><span>sorted by current validation MAE, lower is better</span></div>
              <div className="training-chart-scroll">
                <svg className="training-loss-chart wide" viewBox={`0 0 ${liveLeaderboardChart.width} 224`} preserveAspectRatio="xMinYMin meet" role="img" aria-label="Live model leaderboard">
                  <line x1="0" y1={liveLeaderboardChart.baseline} x2={liveLeaderboardChart.width} y2={liveLeaderboardChart.baseline} stroke="rgba(15,23,42,0.12)" strokeWidth="1" />
                  {liveLeaderboardChart.bars.map((bar) => (
                    <g key={bar.key}>
                      <rect x={bar.x} y={bar.y} width={bar.width} height={bar.height} rx="4" fill={bar.color} opacity="0.92">
                        <title>{`${bar.detail}\n${bar.value.toFixed(3)} deg`}</title>
                      </rect>
                      <text x={bar.x + bar.width * 0.5} y={Math.max(12, bar.y - 4)} textAnchor="middle" fontSize="8.5" fill="#475569">{bar.value.toFixed(2)}</text>
                    </g>
                  ))}
                  {liveLeaderboardChart.labels.map((label) => (
                    <g key={`${label.rank}-${label.label}`}>
                      <text x={label.x} y="194" textAnchor="middle" fontSize="9" fill="#0f172a">#{label.rank}</text>
                      <text x={label.x} y="208" textAnchor="middle" fontSize="10" fill="#64748b">{label.label}</text>
                    </g>
                  ))}
                  <text x="8" y="14" fontSize="9" fill="#64748b">{liveLeaderboardChart.maxValue.toFixed(2)} deg</text>
                </svg>
              </div>
              <div className="training-loss-legend">
                <span>Green: current val MAE</span>
                <span>Orange: current val RMSE</span>
                <span>left to right = best to worst</span>
              </div>
            </div>
          )}

          {comparisonChart && (
            <div className="training-loss-card">
              <div className="training-loss-head"><strong>Model Comparison</strong><span>CV validation + test metrics</span></div>
              <div className="training-chart-scroll">
                <svg className="training-loss-chart wide" viewBox={`0 0 ${comparisonChart.width} 210`} preserveAspectRatio="xMinYMin meet" role="img" aria-label="Model comparison">
                  <line x1="0" y1={comparisonChart.baseline} x2={comparisonChart.width} y2={comparisonChart.baseline} stroke="rgba(15,23,42,0.12)" strokeWidth="1" />
                  {comparisonChart.bars.map((bar) => (
                    <g key={bar.key}>
                      <rect x={bar.x} y={bar.y} width={bar.width} height={bar.height} rx="4" fill={bar.color} opacity="0.92">
                        <title>{`${bar.label}\n${bar.value.toFixed(3)} deg`}</title>
                      </rect>
                      <text x={bar.x + bar.width * 0.5} y={Math.max(12, bar.y - 4)} textAnchor="middle" fontSize="8.5" fill="#475569">{bar.value.toFixed(2)}</text>
                    </g>
                  ))}
                  {comparisonChart.labels.map((label) => (
                    <text key={label.label} x={label.x} y="192" textAnchor="middle" fontSize="10" fill="#64748b">{label.label}</text>
                  ))}
                  <text x="8" y="14" fontSize="9" fill="#64748b">{comparisonChart.maxValue.toFixed(2)} deg</text>
                </svg>
              </div>
              <div className="training-loss-legend">
                <span>Green: CV val MAE</span>
                <span>Teal: test MAE</span>
                <span>Orange: CV val RMSE</span>
                <span>Yellow: test RMSE</span>
              </div>
            </div>
          )}

          <div className="training-model-grid">
            {displayedTrainingModels.map((candidate) => {
              const curveHistory = candidate.finalHistory.length > 1 ? candidate.finalHistory : candidate.history;
              const candidateProgressPercent = round(candidateProgressRatio(candidate) * 100, 1);
              const candidateLossChart = buildChartSeries(
                curveHistory,
                [
                  { key: 'loss', label: 'train loss', color: '#0f766e' },
                  { key: 'valLoss', label: 'val loss', color: '#ea580c' },
                ],
                320,
                160
              );
              const candidateMetricChart = buildChartSeries(
                curveHistory,
                [
                  { key: 'trainMae', label: 'train MAE', color: '#0f766e' },
                  { key: 'valMae', label: 'val MAE', color: '#14b8a6', dash: '6 4' },
                  { key: 'trainRmse', label: 'train RMSE', color: '#ea580c' },
                  { key: 'valRmse', label: 'val RMSE', color: '#f59e0b', dash: '6 4' },
                ],
                320,
                160
              );

              return (
                <div key={candidate.modelName || candidate.label} className="training-model-card">
                  <div className="training-loss-head">
                    <strong>{candidate.label}</strong>
                    <span>{candidate.status === 'done' ? `${candidate.cvFoldCount}x${candidate.cvRepeatCount} CV · best iter ${candidate.bestIteration ?? candidate.epochs}` : `${candidate.phase || candidate.status} · ${candidate.cvRunsCompleted ?? 0}/${candidate.cvRunCount ?? 0} CV runs`}</span>
                  </div>
                  {candidate.message && <div className="inline-note">{candidate.message}</div>}
                  <div className="training-progress-meta">
                    <strong>Run Progress</strong>
                    <span>{candidateProgressPercent.toFixed(1)}%</span>
                  </div>
                  <div className="training-progress-bar">
                    <span
                      style={{
                        width: `${candidateProgressPercent}%`,
                        background: candidate.status === 'error' ? '#dc2626' : candidate.status === 'done' ? '#0f766e' : undefined,
                      }}
                    />
                  </div>
                  <div className="training-prediction-grid">
                    <div className="prediction-card"><strong>Train MAE</strong><span>{candidate.trainMae !== null ? `${candidate.trainMae.toFixed(4)} deg` : 'n/a'}</span></div>
                    <div className="prediction-card"><strong>CV Val MAE</strong><span>{candidate.cvValMae ? `${candidate.cvValMae.mean.toFixed(4)} ± ${candidate.cvValMae.std.toFixed(4)} deg` : candidate.valMae !== null ? `${candidate.valMae.toFixed(4)} deg` : 'n/a'}</span></div>
                    <div className="prediction-card"><strong>Train RMSE</strong><span>{candidate.trainRmse !== null ? `${candidate.trainRmse.toFixed(4)} deg` : 'n/a'}</span></div>
                    <div className="prediction-card"><strong>CV Val RMSE</strong><span>{candidate.cvValRmse ? `${candidate.cvValRmse.mean.toFixed(4)} ± ${candidate.cvValRmse.std.toFixed(4)} deg` : candidate.valRmse !== null ? `${candidate.valRmse.toFixed(4)} deg` : 'n/a'}</span></div>
                    <div className="prediction-card"><strong>Test MAE</strong><span>{candidate.testMae !== null ? `${candidate.testMae.toFixed(4)} deg` : 'n/a'}</span></div>
                    <div className="prediction-card"><strong>Progress</strong><span>{candidateProgressLabel(candidate)}</span></div>
                  </div>
                  {candidate.error && <div className="inline-note warn-note">{candidate.error}</div>}
                  {candidateLossChart && (
                    <div className="training-loss-card">
                      <div className="training-loss-head"><strong>Loss</strong><span>{curveHistory.length} points</span></div>
                      <svg className="training-loss-chart" viewBox="0 0 320 160" preserveAspectRatio="none" role="img" aria-label={`Loss ${candidate.label}`}>
                        {candidateLossChart.series.map((series) => (
                          <polyline key={series.label} fill="none" points={series.points} stroke={series.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" strokeDasharray={series.dash} />
                        ))}
                      </svg>
                      <div className="training-loss-legend">
                        {candidateLossChart.series.map((series) => <span key={series.label}>{series.label}</span>)}
                        <span>{candidateLossChart.min.toFixed(3)} {'->'} {candidateLossChart.max.toFixed(3)}</span>
                      </div>
                    </div>
                  )}
                  {candidateMetricChart && (
                    <div className="training-loss-card">
                      <div className="training-loss-head"><strong>MAE / RMSE</strong><span>train + validation</span></div>
                      <svg className="training-loss-chart" viewBox="0 0 320 160" preserveAspectRatio="none" role="img" aria-label={`MAE RMSE ${candidate.label}`}>
                        {candidateMetricChart.series.map((series) => (
                          <polyline key={series.label} fill="none" points={series.points} stroke={series.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" strokeDasharray={series.dash} />
                        ))}
                      </svg>
                      <div className="training-loss-legend">
                        {candidateMetricChart.series.map((series) => <span key={series.label}>{series.label}</span>)}
                        <span>{candidateMetricChart.min.toFixed(3)} {'->'} {candidateMetricChart.max.toFixed(3)} deg</span>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {trainingBusy && trainingHistory.length > 1 && (
            <div className="training-chart-grid">
              {liveLossChart && (
                <div className="training-loss-card">
                  <div className="training-loss-head"><strong>Last Updated Model Loss</strong><span>{trainingHistory.length} points</span></div>
                  <svg className="training-loss-chart" viewBox="0 0 320 160" preserveAspectRatio="none" role="img" aria-label="Live loss">
                    {liveLossChart.series.map((series) => (
                      <polyline key={series.label} fill="none" points={series.points} stroke={series.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" strokeDasharray={series.dash} />
                    ))}
                  </svg>
                  <div className="training-loss-legend">
                    {liveLossChart.series.map((series) => <span key={series.label}>{series.label}</span>)}
                    <span>{liveLossChart.min.toFixed(3)} {'->'} {liveLossChart.max.toFixed(3)}</span>
                  </div>
                </div>
              )}
              {liveMetricChart && (
                <div className="training-loss-card">
                  <div className="training-loss-head"><strong>Last Updated Model Metrics</strong><span>train + validation</span></div>
                  <svg className="training-loss-chart" viewBox="0 0 320 160" preserveAspectRatio="none" role="img" aria-label="Live metrics">
                    {liveMetricChart.series.map((series) => (
                      <polyline key={series.label} fill="none" points={series.points} stroke={series.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" strokeDasharray={series.dash} />
                    ))}
                  </svg>
                  <div className="training-loss-legend">
                    {liveMetricChart.series.map((series) => <span key={series.label}>{series.label}</span>)}
                    <span>{liveMetricChart.min.toFixed(3)} {'->'} {liveMetricChart.max.toFixed(3)} deg</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* ── Debug data (collapsed) ──────────────────────────── */}
      <details className="advanced-block">
        <summary>Donnees brutes</summary>
        <div className="advanced-body">
          <div className="training-targets">
            {currentStep.outputs.map((output, finger) => (
              <div key={`${currentStep.id}-${FINGER_LABELS[finger]}`} className="teleop-chip"><strong>{FINGER_LABELS[finger]}</strong><span>close {output.close.toFixed(2)} | side {output.side.toFixed(2)}</span></div>
            ))}
          </div>
          {currentPoseTargets && (
            <div className="training-targets" style={{ marginTop: 8 }}>
              {currentPoseTargets.motorTargetsDeg.map((target, motorIndex) => (
                <div key={`${currentStep.id}-motor-${motorIndex}`} className="teleop-chip"><strong>M{motorIndex + 1}</strong><span>{target.toFixed(1)} deg</span></div>
              ))}
            </div>
          )}
          <textarea className="log-textarea tall training-live-json" readOnly value={defaultPoseJsonText} />
          <textarea className="log-textarea tall training-live-json" readOnly value={livePoints.length ? JSON.stringify(livePoints, null, 2) : '[]'} />
        </div>
      </details>
    </div>
  );
}
