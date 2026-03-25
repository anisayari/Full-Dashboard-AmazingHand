import {
  ActivityHandling,
  EndSensitivity,
  GoogleGenAI,
  Modality,
  StartSensitivity,
  TurnCoverage,
  VoiceActivityType,
} from '@google/genai';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  apiPost,
  type GeminiPianoLiveTokenResponse,
  type GeminiPianoPlan,
  type GeminiPianoPlanStep,
  type HandName,
  type PianoFingerName,
} from './api';
import { PcmStreamPlayer } from './audio/pcmStreamPlayer';
import { RealtimeMicStream } from './audio/realtimeMicStream';
import { type NormalizedFingerCommand } from './handPoseModel';

interface FingerVectorDeg {
  close: number;
  side: number;
}

interface PoseTargetResolution {
  vectorTargetsDeg: FingerVectorDeg[];
  motorTargetsDeg: number[];
  motorIds?: number[];
}

interface AIPianoPanelProps {
  connected: boolean;
  speed: number;
  onResolvePoseTargets: (hand: HandName, outputs: NormalizedFingerCommand[]) => PoseTargetResolution | null;
  onSendHandMotorTargets: (hand: HandName, targetsDeg: number[], speed: number) => Promise<void>;
  onFetchHandPositions: (hand: HandName, noisy?: boolean) => Promise<Record<number, number>>;
  onEvent?: (message: string) => void;
  onError?: (message: string) => void;
}

interface GeminiLiveSession {
  sendRealtimeInput: (params: {
    audio?: { data: string; mimeType: string };
    audioStreamEnd?: boolean;
  }) => void;
  sendClientContent?: (params: {
    turns?: Array<{
      role: 'user';
      parts: Array<{ text: string }>;
    }>;
    turnComplete?: boolean;
  }) => void;
  close: () => void | Promise<void>;
}

type LivePhase = 'idle' | 'silence' | 'speaking_input' | 'thinking' | 'speaking_output';

const PIANO_FINGERS = [0, 1, 2] as const;
const SIDE_LIMIT_DEG = 120;
const POSITION_TOLERANCE_DEG = 6;
const POSITION_POLL_MS = 60;
const POSITION_STABLE_POLLS = 2;
const POSITION_WAIT_TIMEOUT_MIN_MS = 1400;
const POSITION_WAIT_TIMEOUT_MAX_MS = 3800;
const DEFAULT_FIXED_NOTES: Record<HandName, [string, string, string]> = {
  left: ['C3', 'D3', 'E3'],
  right: ['C4', 'D4', 'E4'],
};
const DEFAULT_FINGER_SIDE: Record<HandName, [number, number, number]> = {
  left: [0, 0, 0],
  right: [0, 0, 0],
};
const LIVE_AAD_CONFIG = {
  disabled: false,
  startOfSpeechSensitivity: StartSensitivity.START_SENSITIVITY_LOW,
  endOfSpeechSensitivity: EndSensitivity.END_SENSITIVITY_HIGH,
  prefixPaddingMs: 220,
  silenceDurationMs: 520,
};

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function clampSpeed(value: number): number {
  return Math.max(1, Math.min(200, Math.round(Number(value) || 1)));
}

function movementTimeoutMs(speed: number): number {
  return clamp(POSITION_WAIT_TIMEOUT_MAX_MS - clampSpeed(speed) * 12, POSITION_WAIT_TIMEOUT_MIN_MS, POSITION_WAIT_TIMEOUT_MAX_MS);
}

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function handLabel(hand: HandName): string {
  return hand === 'left' ? 'Main gauche' : 'Main droite';
}

function fingerLabel(fingerIndex: number): string {
  if (fingerIndex === 0) {
    return 'Index';
  }
  if (fingerIndex === 1) {
    return 'Middle';
  }
  if (fingerIndex === 2) {
    return 'Ring';
  }
  return 'Thumb';
}

function pianoFingerToIndex(finger: PianoFingerName): number {
  if (finger === 'index') {
    return 0;
  }
  if (finger === 'middle') {
    return 1;
  }
  return 2;
}

function pianoFingerLabel(finger: PianoFingerName): string {
  return fingerLabel(pianoFingerToIndex(finger));
}

function emptyActiveState(): Record<HandName, number | null> {
  return { left: null, right: null };
}

function emptyEnabledState(): Record<HandName, boolean> {
  return { left: true, right: true };
}

function noteRegexSafe(value: string): string {
  return value.trim().toUpperCase().replace(/[^A-G0-8#B]/g, '');
}

function livePhaseLabel(phase: LivePhase): string {
  if (phase === 'speaking_input') {
    return 'Tu parles';
  }
  if (phase === 'thinking') {
    return 'Gemini reflechit';
  }
  if (phase === 'speaking_output') {
    return 'Gemini parle';
  }
  if (phase === 'silence') {
    return 'Silence detecte';
  }
  return 'En veille';
}

function parseNotesFromText(
  text: string,
  fixedNotes: Record<HandName, [string, string, string]>,
): GeminiPianoPlanStep[] {
  let source = text;

  // Strip thinking blocks: **Title** followed by reasoning text
  if (source.includes('**')) {
    const lastIdx = source.lastIndexOf('**');
    if (lastIdx >= 0) {
      const afterThinking = source.substring(lastIdx + 2).trim();
      if (afterThinking.length > 5) {
        console.log('[GeminiLive] stripped thinking, remaining:', afterThinking.substring(0, 150));
        source = afterThinking;
      }
    }
  }

  // If remaining text still mixes English explanation + French response,
  // try to isolate the last sentence group containing notes.
  const sentences = source.split(/(?<=[.!?])\s+/).filter((s) => s.trim().length > 2);
  if (sentences.length > 2) {
    const noteTest = /[A-Ga-g][#b]?\d/;
    let lastNoteGroupStart = -1;
    for (let i = sentences.length - 1; i >= 0; i -= 1) {
      if (noteTest.test(sentences[i])) {
        lastNoteGroupStart = i;
      } else if (lastNoteGroupStart >= 0) {
        break;
      }
    }
    if (lastNoteGroupStart >= 0 && lastNoteGroupStart > 0) {
      source = sentences.slice(lastNoteGroupStart).join(' ');
      console.log('[GeminiLive] isolated last note group:', source.substring(0, 150));
    }
  }

  const allMatches = Array.from(source.matchAll(/\b([A-Ga-g][#b]?\d)\b/g));
  if (allMatches.length === 0) {
    return [];
  }

  const fingerNames: PianoFingerName[] = ['index', 'middle', 'ring'];
  const steps: GeminiPianoPlanStep[] = [];
  for (const m of allMatches) {
    const note = (m[1] ?? m[0]).toUpperCase();
    let found = false;
    for (const hand of ['left', 'right'] as HandName[]) {
      const idx = fixedNotes[hand].findIndex((n) => n.toUpperCase() === note);
      if (idx >= 0) {
        steps.push({ key: note, hand, finger: fingerNames[idx], duration_ms: 200 });
        found = true;
        break;
      }
    }
    if (!found) {
      console.log('[GeminiLive] note ignoree (pas dans les notes fixes):', note);
    }
  }
  return steps;
}

function analyzePlanCoverage(
  steps: GeminiPianoPlanStep[],
  fixedNotes: Record<HandName, [string, string, string]>,
): {
  handCounts: Record<HandName, number>;
  missingNotes: string[];
  usesBothHands: boolean;
  usesAllFixedNotes: boolean;
} {
  const handCounts: Record<HandName, number> = { left: 0, right: 0 };
  const usedNotes = new Set<string>();
  for (const step of steps) {
    handCounts[step.hand] += 1;
    usedNotes.add(step.key.toUpperCase());
  }
  const requiredNotes = [...fixedNotes.left, ...fixedNotes.right]
    .map((note) => note.toUpperCase())
    .filter((note, index, arr) => arr.indexOf(note) === index);
  const missingNotes = requiredNotes.filter((note) => !usedNotes.has(note));
  return {
    handCounts,
    missingNotes,
    usesBothHands: handCounts.left > 0 && handCounts.right > 0,
    usesAllFixedNotes: missingNotes.length === 0,
  };
}

function buildLiveBalanceRetryPrompt(fixedNotes: Record<HandName, [string, string, string]>): string {
  const allNotes = [...fixedNotes.left, ...fixedNotes.right].join(', ');
  return (
    "Regenere immediatement une nouvelle melodie plus equilibree. "
    + "Contraintes absolues: utilise les deux mains dans la meme sequence, et fais apparaitre au moins une fois chacune des 6 notes fixes suivantes: "
    + `${allNotes}. `
    + "Reponds uniquement par une phrase tres courte puis la liste complete des notes separees par des virgules."
  );
}

function base64ToBytes(base64: string): Uint8Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]!);
  }
  return btoa(binary);
}

function inlineDataToBlob(inlineData: unknown): Blob | null {
  if (inlineData instanceof Blob) {
    return inlineData;
  }
  if (!inlineData || typeof inlineData !== 'object') {
    return null;
  }
  const record = inlineData as { data?: unknown; mimeType?: unknown; mime_type?: unknown };
  const data = typeof record.data === 'string' ? record.data.trim() : '';
  if (!data) {
    return null;
  }
  const mimeType = typeof record.mimeType === 'string'
    ? record.mimeType
    : typeof record.mime_type === 'string'
      ? record.mime_type
      : 'application/octet-stream';
  const bytes = base64ToBytes(data);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Blob([copy as unknown as BlobPart], { type: mimeType });
}

export default function AIPianoPanel({
  connected,
  speed,
  onResolvePoseTargets,
  onSendHandMotorTargets,
  onFetchHandPositions,
  onEvent,
  onError,
}: AIPianoPanelProps): JSX.Element {
  const [running, setRunning] = useState<boolean>(false);
  const [status, setStatus] = useState<string>('Pret');
  const [teleopSpeed, setTeleopSpeed] = useState<number>(() => clampSpeed(speed));
  const [pressMs, setPressMs] = useState<number>(150);
  const [releaseMs, setReleaseMs] = useState<number>(110);
  const [enabledByHand, setEnabledByHand] = useState<Record<HandName, boolean>>(emptyEnabledState);
  const [fixedNotesByHand, setFixedNotesByHand] = useState<Record<HandName, [string, string, string]>>(DEFAULT_FIXED_NOTES);
  const [fingerSideByHand, setFingerSideByHand] = useState<Record<HandName, [number, number, number]>>(DEFAULT_FINGER_SIDE);
  const [activeFingerByHand, setActiveFingerByHand] = useState<Record<HandName, number | null>>(emptyActiveState);
  const [sequenceStep, setSequenceStep] = useState<number>(0);
  const [activeNote, setActiveNote] = useState<string>('');
  const [geminiPlan, setGeminiPlan] = useState<GeminiPianoPlan | null>(null);
  const [liveVoiceActive, setLiveVoiceActive] = useState<boolean>(false);
  const [liveVoiceBusy, setLiveVoiceBusy] = useState<boolean>(false);
  const [liveInputTranscript, setLiveInputTranscript] = useState<string>('');
  const [liveOutputTranscript, setLiveOutputTranscript] = useState<string>('');
  const [liveModelName, setLiveModelName] = useState<string>('');
  const [liveMicLevel, setLiveMicLevel] = useState<number>(0);
  const [liveOutputLevel, setLiveOutputLevel] = useState<number>(0);
  const [livePhase, setLivePhase] = useState<LivePhase>('idle');

  const runningRef = useRef<boolean>(false);
  const stopRef = useRef<boolean>(false);
  const enabledByHandRef = useRef<Record<HandName, boolean>>(emptyEnabledState());
  const fixedNotesByHandRef = useRef<Record<HandName, [string, string, string]>>(DEFAULT_FIXED_NOTES);
  const fingerSideByHandRef = useRef<Record<HandName, [number, number, number]>>(DEFAULT_FINGER_SIDE);
  const teleopSpeedRef = useRef<number>(clampSpeed(speed));
  const pressMsRef = useRef<number>(150);
  const releaseMsRef = useRef<number>(110);
  const geminiPlanRef = useRef<GeminiPianoPlan | null>(null);
  const liveSessionRef = useRef<GeminiLiveSession | null>(null);
  const liveMicRef = useRef<RealtimeMicStream | null>(null);
  const livePlayerRef = useRef<PcmStreamPlayer | null>(null);
  const liveSilenceTimerRef = useRef<number | null>(null);
  const liveLastPromptRef = useRef<string>('');
  const liveInputAccRef = useRef<string>('');
  const liveOutputAccRef = useRef<string>('');
  const handleLiveServerMessageRef = useRef<((message: any) => void) | null>(null);
  const liveAudioChunkCountRef = useRef<number>(0);
  const liveServerMsgCountRef = useRef<number>(0);
  const liveTurnCountRef = useRef<number>(0);
  const liveBalanceRetryRef = useRef<number>(0);

  useEffect(() => {
    runningRef.current = running;
  }, [running]);

  useEffect(() => {
    setTeleopSpeed(clampSpeed(speed));
  }, [speed]);

  useEffect(() => {
    enabledByHandRef.current = enabledByHand;
  }, [enabledByHand]);

  useEffect(() => {
    fixedNotesByHandRef.current = fixedNotesByHand;
  }, [fixedNotesByHand]);

  useEffect(() => {
    fingerSideByHandRef.current = fingerSideByHand;
  }, [fingerSideByHand]);

  useEffect(() => {
    teleopSpeedRef.current = teleopSpeed;
  }, [teleopSpeed]);

  useEffect(() => {
    pressMsRef.current = pressMs;
  }, [pressMs]);

  useEffect(() => {
    releaseMsRef.current = releaseMs;
  }, [releaseMs]);

  useEffect(() => {
    geminiPlanRef.current = geminiPlan;
  }, [geminiPlan]);

  const fixedNotesPayload = useMemo(() => ({
    left: [...fixedNotesByHand.left],
    right: [...fixedNotesByHand.right],
  }), [fixedNotesByHand.left, fixedNotesByHand.right]);

  const buildPoseOutputs = useCallback((hand: HandName, activeFinger: number | null): NormalizedFingerCommand[] => {
    const sideValues = fingerSideByHandRef.current[hand] ?? [0, 0, 0];
    return [
      { close: activeFinger === 0 ? 1 : 0, side: clamp((sideValues[0] ?? 0) / SIDE_LIMIT_DEG, -1, 1) },
      { close: activeFinger === 1 ? 1 : 0, side: clamp((sideValues[1] ?? 0) / SIDE_LIMIT_DEG, -1, 1) },
      { close: activeFinger === 2 ? 1 : 0, side: clamp((sideValues[2] ?? 0) / SIDE_LIMIT_DEG, -1, 1) },
      { close: 0, side: 0 },
    ];
  }, []);

  const resolvePose = useCallback((hand: HandName, activeFinger: number | null): PoseTargetResolution => {
    const resolved = onResolvePoseTargets(hand, buildPoseOutputs(hand, activeFinger));
    if (!resolved || !Array.isArray(resolved.motorTargetsDeg) || resolved.motorTargetsDeg.length < 8) {
      throw new Error(`Main ${hand}: mapping IA piano indisponible`);
    }
    return resolved;
  }, [buildPoseOutputs, onResolvePoseTargets]);

  const sendPose = useCallback(async (targetHands: HandName[], activeFinger: number | null) => {
    const uniqueHands = Array.from(new Set(targetHands));
    if (uniqueHands.length === 0) {
      setActiveFingerByHand(emptyActiveState());
      return [] as Array<{ hand: HandName; resolved: PoseTargetResolution }>;
    }

    const applied = await Promise.all(
      uniqueHands.map(async (hand) => {
        const resolved = resolvePose(hand, activeFinger);
        await onSendHandMotorTargets(hand, resolved.motorTargetsDeg, teleopSpeedRef.current);
        return { hand, resolved };
      })
    );

    setActiveFingerByHand((prev) => {
      const next = { ...prev };
      for (const hand of uniqueHands) {
        next[hand] = activeFinger;
      }
      return next;
    });

    return applied;
  }, [onSendHandMotorTargets, resolvePose]);

  const waitForPose = useCallback(
    async (applied: Array<{ hand: HandName; resolved: PoseTargetResolution }>) => {
      await Promise.all(
        applied.map(async ({ hand, resolved }) => {
          const motorIds = Array.isArray(resolved.motorIds)
            ? resolved.motorIds.map((value) => Number(value)).filter((value) => Number.isFinite(value) && value > 0).slice(0, 8)
            : [];
          const targets = resolved.motorTargetsDeg
            .slice(0, motorIds.length || 8)
            .map((value) => Number(value))
            .filter((value) => Number.isFinite(value));
          if (motorIds.length === 0 || targets.length !== motorIds.length) {
            return;
          }

          const deadline = performance.now() + movementTimeoutMs(teleopSpeedRef.current);
          let stableHits = 0;
          while (!stopRef.current) {
            try {
              const positions = await onFetchHandPositions(hand, false);
              const reached = motorIds.every((motorId, index) => {
                const current = positions[motorId];
                const target = targets[index];
                return Number.isFinite(current) && Math.abs(current - target) <= POSITION_TOLERANCE_DEG;
              });
              if (reached) {
                stableHits += 1;
                if (stableHits >= POSITION_STABLE_POLLS) {
                  return;
                }
              } else {
                stableHits = 0;
              }
            } catch {
              stableHits = 0;
            }

            if (performance.now() >= deadline) {
              console.warn('[AIPiano] waitForPose timeout', { hand, motorIds, targets });
              return;
            }
            await wait(POSITION_POLL_MS);
          }
        })
      );
    },
    [onFetchHandPositions]
  );

  const clearLiveSilenceTimer = useCallback(() => {
    if (liveSilenceTimerRef.current !== null) {
      window.clearTimeout(liveSilenceTimerRef.current);
      liveSilenceTimerRef.current = null;
    }
  }, []);

  const scheduleLiveSilence = useCallback(() => {
    clearLiveSilenceTimer();
    liveSilenceTimerRef.current = window.setTimeout(() => {
      setLivePhase((current) => {
        if (!liveSessionRef.current) {
          return 'idle';
        }
        if (current === 'speaking_input') {
          return current;
        }
        return 'silence';
      });
    }, 380);
  }, [clearLiveSilenceTimer]);

  const stopLiveVoice = useCallback(async () => {
    console.log('[GeminiLive] stopLiveVoice called');
    clearLiveSilenceTimer();
    const session = liveSessionRef.current;
    liveSessionRef.current = null;
    if (session) {
      try {
        session.sendRealtimeInput({ audioStreamEnd: true });
      } catch (err) {
        console.warn('[GeminiLive] audioStreamEnd error:', err);
      }
      try {
        await session.close();
      } catch (err) {
        console.warn('[GeminiLive] session close error:', err);
      }
    }
    const mic = liveMicRef.current;
    liveMicRef.current = null;
    if (mic) {
      try {
        await mic.stop();
      } catch {
        // Ignore mic cleanup errors.
      }
    }
    const player = livePlayerRef.current;
    livePlayerRef.current = null;
    if (player) {
      try {
        await player.dispose();
      } catch {
        // Ignore player cleanup errors.
      }
    }
    setLiveVoiceActive(false);
    setLiveVoiceBusy(false);
    setLiveInputTranscript('');
    setLiveOutputTranscript('');
    setLiveModelName('');
    setLiveMicLevel(0);
    setLiveOutputLevel(0);
    setLivePhase('idle');
    liveLastPromptRef.current = '';
    liveInputAccRef.current = '';
    liveOutputAccRef.current = '';
    liveBalanceRetryRef.current = 0;
  }, [clearLiveSilenceTimer]);

  const stopSequence = useCallback(async () => {
    stopRef.current = true;
    setRunning(false);
    setStatus('Arret...');
    setActiveNote('');
    try {
      const reset = await sendPose(['left', 'right'], null);
      await waitForPose(reset);
      setStatus('Pret');
      onEvent?.('IA Piano stopped');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setStatus(`Erreur stop: ${message}`);
      onError?.(message);
    }
  }, [onError, onEvent, sendPose, waitForPose]);

  const enqueueLiveAudio = useCallback((incoming: Blob) => {
    if (!livePlayerRef.current) {
      livePlayerRef.current = new PcmStreamPlayer();
    }
    clearLiveSilenceTimer();
    setLivePhase('speaking_output');
    void livePlayerRef.current.playBlob(incoming, (level) => {
      setLiveOutputLevel(level);
      if (level > 0.02) {
        clearLiveSilenceTimer();
        setLivePhase('speaking_output');
        return;
      }
      scheduleLiveSilence();
    }).catch((err) => {
      const message = err instanceof Error ? err.message : String(err);
      onError?.(message);
    });
  }, [clearLiveSilenceTimer, onError, scheduleLiveSilence]);

  const startSequence = useCallback(async () => {
    if (runningRef.current) {
      return;
    }
    if (!connected) {
      const message = 'Connect controller before starting IA Piano.';
      setStatus(message);
      onError?.(message);
      return;
    }
    const initialHands = (['left', 'right'] as HandName[]).filter((hand) => enabledByHandRef.current[hand]);
    if (initialHands.length === 0) {
      const message = 'Active au moins une main pour lancer la sequence.';
      setStatus(message);
      onError?.(message);
      return;
    }

    stopRef.current = false;
    setRunning(true);
    const plan = geminiPlanRef.current;
    setStatus(plan ? 'Plan Gemini en cours...' : 'Sequence piano en cours...');
    onEvent?.(
      plan
        ? `IA Piano started with Gemini (${plan.steps.length} touches)`
        : `IA Piano started (${initialHands.map(handLabel).join(' + ')})`
    );

    const resolveStepFingerIndex = (step: GeminiPianoPlanStep): number => {
      const fixedNotes = fixedNotesByHandRef.current[step.hand] ?? DEFAULT_FIXED_NOTES[step.hand];
      const matched = fixedNotes.findIndex((note) => note === step.key);
      if (matched >= 0) {
        return matched;
      }
      return pianoFingerToIndex(step.finger);
    };

    const runGeminiPlan = async (basePlan: GeminiPianoPlan): Promise<void> => {
      let step = 0;
      while (!stopRef.current) {
        const currentPlan = geminiPlanRef.current ?? basePlan;
        const steps = currentPlan.steps;
        if (!Array.isArray(steps) || steps.length === 0) {
          break;
        }
        const current = steps[step % steps.length];
        if (!enabledByHandRef.current[current.hand]) {
          step += 1;
          continue;
        }
        const fingerIndex = resolveStepFingerIndex(current);
        setSequenceStep(step);
        setActiveNote(current.key);
        setStatus(`Gemini: ${current.key} · ${handLabel(current.hand)} · ${fingerLabel(fingerIndex)}`);
        const reset = await sendPose([current.hand], null);
        await waitForPose(reset);
        if (stopRef.current) {
          break;
        }
        const press = await sendPose([current.hand], fingerIndex);
        await waitForPose(press);
        if (stopRef.current) {
          break;
        }
        await wait(clamp(Number(current.duration_ms) || 180, 60, 1500));
        if (stopRef.current) {
          break;
        }
        const release = await sendPose([current.hand], null);
        await waitForPose(release);
        if (stopRef.current) {
          break;
        }
        await wait(clamp(releaseMsRef.current, 20, 2000));
        step += 1;
      }
    };

    const runFallbackLoop = async (): Promise<void> => {
      let step = 0;
      while (!stopRef.current) {
        const currentPlan = geminiPlanRef.current;
        if (currentPlan && currentPlan.steps.length > 0) {
          await runGeminiPlan(currentPlan);
          return;
        }
        const activeHands = (['left', 'right'] as HandName[]).filter((hand) => enabledByHandRef.current[hand]);
        if (activeHands.length === 0) {
          setStatus('Aucune main active');
          break;
        }
        const finger = PIANO_FINGERS[step % PIANO_FINGERS.length];
        const activeHand = activeHands[step % activeHands.length];
        const activeFixedNote = fixedNotesByHandRef.current[activeHand]?.[finger] || '';
        setSequenceStep(step);
        setActiveNote(activeFixedNote);
        setStatus(`Sequence simple: ${activeFixedNote || fingerLabel(finger)}`);
        const press = await sendPose([activeHand], finger);
        await waitForPose(press);
        if (stopRef.current) {
          break;
        }
        await wait(clamp(pressMsRef.current, 40, 2000));
        if (stopRef.current) {
          break;
        }
        const release = await sendPose([activeHand], null);
        await waitForPose(release);
        if (stopRef.current) {
          break;
        }
        await wait(clamp(releaseMsRef.current, 20, 2000));
        step += 1;
      }
    };

    try {
      if (plan && plan.steps.length > 0) {
        await runGeminiPlan(plan);
      } else {
        await runFallbackLoop();
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setStatus(`Erreur sequence: ${message}`);
      onError?.(message);
    } finally {
      runningRef.current = false;
      setRunning(false);
      setActiveNote('');
      try {
        const reset = await sendPose(['left', 'right'], null);
        await waitForPose(reset);
      } catch {
        // Ignore rest pose cleanup errors.
      }
      if (!stopRef.current) {
        setStatus('Pret');
      }
    }
  }, [connected, onError, onEvent, sendPose, waitForPose]);

  const handleLiveServerMessage = useCallback((message: any) => {
    liveServerMsgCountRef.current += 1;
    const msgNum = liveServerMsgCountRef.current;
    console.log('[GeminiLive] ⬇ msg#' + msgNum, 'keys:', Object.keys(message ?? {}));

    const voiceActivityType = message?.voiceActivity?.voiceActivityType;
    if (voiceActivityType != null) {
      console.log('[GeminiLive] voiceActivity:', voiceActivityType);
    }
    if (voiceActivityType === VoiceActivityType.ACTIVITY_START) {
      console.log('[GeminiLive] ACTIVITY_START — turn#' + liveTurnCountRef.current, 'resetting output acc');
      clearLiveSilenceTimer();
      livePlayerRef.current?.reset();
      setLiveOutputLevel(0);
      setLivePhase('speaking_input');
      liveOutputAccRef.current = '';
      setLiveOutputTranscript('');
    } else if (voiceActivityType === VoiceActivityType.ACTIVITY_END) {
      console.log('[GeminiLive] ACTIVITY_END — turn#' + liveTurnCountRef.current);
      clearLiveSilenceTimer();
      setLivePhase('thinking');
    }

    if (message?.setupComplete) {
      console.log('[GeminiLive] setupComplete received');
    }

    const serverContent = message?.serverContent;
    if (!serverContent) {
      return;
    }

    if (serverContent.interrupted) {
      console.log('[GeminiLive] interrupted');
      livePlayerRef.current?.reset();
      setLiveOutputLevel(0);
      scheduleLiveSilence();
    }

    const inputTranscript = serverContent.inputTranscription?.text;
    if (typeof inputTranscript === 'string') {
      const finished = !!serverContent.inputTranscription?.finished;
      liveInputAccRef.current += inputTranscript;
      console.log('[GeminiLive] inputTranscription acc:', JSON.stringify(liveInputAccRef.current), 'finished:', finished);
      setLiveInputTranscript(liveInputAccRef.current);
      if (finished) {
        liveLastPromptRef.current = liveInputAccRef.current.trim();
        liveInputAccRef.current = '';
      }
    }

    const outputTranscript = serverContent.outputTranscription?.text;
    if (typeof outputTranscript === 'string') {
      liveOutputAccRef.current += outputTranscript;
      console.log('[GeminiLive] outputTranscription acc:', JSON.stringify(liveOutputAccRef.current));
      setLiveOutputTranscript(liveOutputAccRef.current);
      clearLiveSilenceTimer();
      setLivePhase('speaking_output');
    }

    const modelTurnParts = serverContent.modelTurn?.parts;
    if (Array.isArray(modelTurnParts)) {
      for (const part of modelTurnParts) {
        const maybeAudio = inlineDataToBlob(part?.inlineData);
        if (maybeAudio) {
          enqueueLiveAudio(maybeAudio);
        } else if (typeof part?.text === 'string' && part.text.trim()) {
          liveOutputAccRef.current += part.text.trim() + ' ';
          setLiveOutputTranscript(liveOutputAccRef.current);
          clearLiveSilenceTimer();
          setLivePhase('speaking_output');
        }
      }
    }

    if (serverContent.turnComplete) {
      liveTurnCountRef.current += 1;
      const turnNum = liveTurnCountRef.current;
      const fullOutput = liveOutputAccRef.current.trim();
      console.log('[GeminiLive] turnComplete #' + turnNum, '— full output:', JSON.stringify(fullOutput),
        'runningRef:', runningRef.current, 'connected:', connected);
      if (fullOutput) {
        const steps = parseNotesFromText(fullOutput, fixedNotesByHandRef.current);
        if (steps.length > 0) {
          const coverage = analyzePlanCoverage(steps, fixedNotesByHandRef.current);
          console.log('[GeminiLive] notes parsees:', steps.map((s) => s.key).join(', '), coverage);
          if ((!coverage.usesBothHands || !coverage.usesAllFixedNotes) && liveBalanceRetryRef.current < 2) {
            const retryPrompt = buildLiveBalanceRetryPrompt(fixedNotesByHandRef.current);
            const session = liveSessionRef.current;
            if (session?.sendClientContent) {
              liveBalanceRetryRef.current += 1;
              liveOutputAccRef.current = '';
              setLiveOutputTranscript('');
              setLivePhase('thinking');
              setStatus('Gemini: reequilibrage 2 mains...');
              onEvent?.(
                `Gemini live retry ${liveBalanceRetryRef.current}: deux mains=${coverage.usesBothHands}, notes manquantes=${coverage.missingNotes.join(', ') || 'aucune'}`
              );
              session.sendClientContent({
                turns: [{ role: 'user', parts: [{ text: retryPrompt }] }],
                turnComplete: true,
              });
              return;
            }
          }
          liveBalanceRetryRef.current = 0;
          const plan: GeminiPianoPlan = {
            title: 'Live',
            summary: `${steps.length} notes detectees · left ${coverage.handCounts.left} · right ${coverage.handCounts.right}`,
            tempo_bpm: 120,
            spoken_text: '',
            steps,
          };
          setGeminiPlan(plan);
          geminiPlanRef.current = plan;
          setSequenceStep(0);
          setActiveNote('');
          setStatus(`Notes detectees: ${steps.map((s) => s.key).join(' ')}`);
          onEvent?.(`Notes live: ${steps.length} touches`);
          if (connected && !runningRef.current) {
            void startSequence();
          }
        } else {
          console.log('[GeminiLive] aucune note trouvee dans la reponse');
        }
      }
      liveOutputAccRef.current = '';
      scheduleLiveSilence();

      const ws = (liveSessionRef.current as any)?.conn as WebSocket | undefined;
      if (ws) {
        console.log('[GeminiLive] post-turnComplete ws.readyState:', ws.readyState,
          '(0=CONNECTING 1=OPEN 2=CLOSING 3=CLOSED)');
      }
    }
  }, [clearLiveSilenceTimer, connected, enqueueLiveAudio, onError, onEvent, scheduleLiveSilence, startSequence]);

  handleLiveServerMessageRef.current = handleLiveServerMessage;

  const startLiveVoice = useCallback(async () => {
    if (liveVoiceActive || liveVoiceBusy) {
      return;
    }

    clearLiveSilenceTimer();
    setLiveVoiceBusy(true);
    setStatus('Connexion Gemini Live...');
    try {
      const tokenResponse = await apiPost<GeminiPianoLiveTokenResponse>('/api/ai/piano/live-token', {
        fixed_notes_by_hand: fixedNotesPayload,
      });
      console.log('[GeminiLive] token received, model:', tokenResponse.model, 'tokenLen:', tokenResponse.token?.length);
      const ai = new GoogleGenAI({
        apiKey: tokenResponse.token,
        apiVersion: 'v1alpha',
      });

      console.log('[GeminiLive] connecting to live session...');
      const session = await ai.live.connect({
        model: tokenResponse.model,
        config: {
          responseModalities: [Modality.AUDIO],
          thinkingConfig: { thinkingBudget: 0 },
          inputAudioTranscription: {},
          outputAudioTranscription: {},
          realtimeInputConfig: {
            automaticActivityDetection: LIVE_AAD_CONFIG,
            activityHandling: ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
            turnCoverage: TurnCoverage.TURN_INCLUDES_ONLY_ACTIVITY,
          },
        },
        callbacks: {
          onopen: () => {
            console.log('[GeminiLive] ✅ session opened');
            setStatus('Gemini Live connecte');
            setLiveVoiceActive(true);
            setLiveVoiceBusy(false);
            setLiveModelName(tokenResponse.model);
            setLivePhase('silence');
          },
          onmessage: (event) => {
            handleLiveServerMessageRef.current?.(event);
          },
          onerror: (event) => {
            console.error('[GeminiLive] ❌ session error:', event);
            const message = event?.message || 'Gemini Live error';
            setStatus(`Erreur live: ${message}`);
            setLivePhase('idle');
            onError?.(message);
          },
          onclose: (event) => {
            console.warn('[GeminiLive] ⚠️ SESSION CLOSED — event:', JSON.stringify(event),
              'after', liveServerMsgCountRef.current, 'msgs,', liveTurnCountRef.current, 'turns');
            clearLiveSilenceTimer();
            liveSessionRef.current = null;
            setLiveVoiceActive(false);
            setLiveVoiceBusy(false);
            setLiveMicLevel(0);
            setLiveOutputLevel(0);
            setLivePhase('idle');
            setStatus('Gemini Live ferme (session closed)');
          },
        },
      });
      console.log('[GeminiLive] session object:', typeof session, Object.keys(session ?? {}));
      liveSessionRef.current = session as GeminiLiveSession;

      livePlayerRef.current = new PcmStreamPlayer();

      const mic = new RealtimeMicStream(
        (audio) => {
          const sess = liveSessionRef.current;
          if (!sess) {
            return;
          }
          audio.arrayBuffer().then((buf) => {
            const base64 = arrayBufferToBase64(buf);
            if (base64.length < 20) {
              return;
            }
            liveAudioChunkCountRef.current += 1;
            const n = liveAudioChunkCountRef.current;
            if (n <= 3 || n % 200 === 0) {
              const ws = (sess as any).conn as WebSocket | undefined;
              const wsState = ws ? ws.readyState : -1;
              console.log('[GeminiLive] ⬆ audio #' + n, base64.length, 'ch, ws:', wsState,
                'srvMsgs:', liveServerMsgCountRef.current, 'turns:', liveTurnCountRef.current);
            }
            try {
              sess.sendRealtimeInput({
                audio: {
                  data: base64,
                  mimeType: audio.type || 'audio/pcm;rate=16000',
                },
              });
            } catch (sendErr) {
              console.error('[GeminiLive] sendRealtimeInput threw:', sendErr);
            }
          }).catch((err) => {
            console.error('[GeminiLive] audio send error:', err);
          });
        },
        (level) => {
          setLiveMicLevel(level);
          if (!liveSessionRef.current || level > 0.02) {
            clearLiveSilenceTimer();
            return;
          }
          scheduleLiveSilence();
        },
      );
      console.log('[GeminiLive] starting mic at 16kHz...');
      await mic.start({
        autoGainControl: true,
        noiseSuppression: true,
        echoCancellation: true,
        sampleRate: 16000,
      });
      liveMicRef.current = mic;
      console.log('[GeminiLive] ✅ mic started');

      liveAudioChunkCountRef.current = 0;
      liveServerMsgCountRef.current = 0;
      liveTurnCountRef.current = 0;
      liveBalanceRetryRef.current = 0;
      setLiveInputTranscript('');
      setLiveOutputTranscript('');
      setStatus('Gemini Live pret, micro ouvert');
      onEvent?.('Gemini Live started');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setStatus(`Erreur live: ${message}`);
      setLiveVoiceBusy(false);
      onError?.(message);
      await stopLiveVoice();
    }
  }, [clearLiveSilenceTimer, fixedNotesPayload, liveVoiceActive, liveVoiceBusy, onError, onEvent, scheduleLiveSilence, stopLiveVoice]);

  useEffect(() => {
    return () => {
      stopRef.current = true;
      void stopLiveVoice();
    };
  }, [stopLiveVoice]);

  useEffect(() => {
    if (!connected && runningRef.current) {
      void stopSequence();
    }
  }, [connected, stopSequence]);

  const handleManualFinger = useCallback(async (hand: HandName, fingerIndex: number) => {
    try {
      setStatus(`${handLabel(hand)}: test ${fingerLabel(fingerIndex)}`);
      setActiveNote(fixedNotesByHandRef.current[hand]?.[fingerIndex] || '');
      await sendPose([hand], fingerIndex);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setStatus(`Erreur test: ${message}`);
      onError?.(message);
    }
  }, [onError, sendPose]);

  const handleOpenHand = useCallback(async (hand: HandName) => {
    try {
      const reset = await sendPose([hand], null);
      await waitForPose(reset);
      setStatus(`${handLabel(hand)}: repos`);
      setActiveNote('');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setStatus(`Erreur reset: ${message}`);
      onError?.(message);
    }
  }, [onError, sendPose, waitForPose]);

  const statusClass = useMemo(() => {
    if (!connected) {
      return 'warn';
    }
    if (running || liveVoiceActive) {
      return 'ok';
    }
    return 'neutral';
  }, [connected, liveVoiceActive, running]);

  const currentPlanStepIndex = useMemo(() => {
    if (!geminiPlan || geminiPlan.steps.length === 0) {
      return -1;
    }
    return sequenceStep % geminiPlan.steps.length;
  }, [geminiPlan, sequenceStep]);

  return (
    <div className="piano-panel">
      <div className="piano-head">
        <div>
          <h3>IA Piano</h3>
          <p>Chaque main reste fixe sur 3 notes. Gemini peut recevoir ta voix en direct, parler en retour, et generer automatiquement les touches a jouer.</p>
        </div>
        <span className={`pill ${statusClass}`}>{status}</span>
      </div>

      <section className="piano-live-card">
        <div className="piano-live-head">
          <div>
            <strong>Gemini Live</strong>
            <span>Micro ouvert en continu, reponse vocale auto, meters audio, et detection auto du silence.</span>
          </div>
          <div className="piano-gemini-actions">
            <button type="button" onClick={() => void startLiveVoice()} disabled={liveVoiceActive || liveVoiceBusy}>
              {liveVoiceBusy ? 'Connexion...' : liveVoiceActive ? 'Micro actif' : 'Activer la voix live'}
            </button>
            <button type="button" className="secondary" onClick={() => void stopLiveVoice()} disabled={!liveVoiceActive && !liveVoiceBusy}>
              Couper la voix
            </button>
          </div>
        </div>

        <div className="piano-live-meter-grid">
          <div className="piano-live-meter">
            <div className="piano-live-meter-head">
              <strong>Input</strong>
              <span>{Math.round(liveMicLevel * 100)}%</span>
            </div>
            <div className="piano-live-meter-track">
              <span style={{ width: `${Math.round(liveMicLevel * 100)}%` }} />
            </div>
          </div>
          <div className="piano-live-meter">
            <div className="piano-live-meter-head">
              <strong>Output</strong>
              <span>{Math.round(liveOutputLevel * 100)}%</span>
            </div>
            <div className="piano-live-meter-track output">
              <span style={{ width: `${Math.round(liveOutputLevel * 100)}%` }} />
            </div>
          </div>
        </div>

        <div className="piano-live-badges">
          <span className={`piano-live-badge ${liveVoiceActive ? 'active' : ''}`}>{livePhaseLabel(livePhase)}</span>
          <span className={`piano-live-badge ${liveMicLevel > 0.045 ? 'hot' : ''}`}>Mic {liveMicLevel > 0.045 ? 'ouvert' : 'calme'}</span>
          <span className={`piano-live-badge ${liveOutputLevel > 0.02 ? 'hot' : ''}`}>Audio {liveOutputLevel > 0.02 ? 'en cours' : 'stop'}</span>
        </div>

        <div className="piano-transcript-grid">
          <div className="piano-transcript-box">
            <strong>Toi</strong>
            <span>{liveInputTranscript || 'Le texte detecte par le micro apparait ici.'}</span>
          </div>
          <div className="piano-transcript-box">
            <strong>Gemini</strong>
            <span>{liveOutputTranscript || 'La reponse vocale / texte de Gemini apparait ici.'}</span>
          </div>
        </div>

        <div className="piano-footer">
          <span>{liveModelName ? `Modele live: ${liveModelName}` : 'Modele live non demarre'}</span>
          <span>{liveVoiceActive ? 'Micro ouvert' : 'Micro coupe'}</span>
          <span>VAD Gemini actif: coupure auto sur silence + barge-in</span>
          <span>Le plan piano se met a jour automatiquement a la fin de ta phrase</span>
        </div>
      </section>

      {geminiPlan && geminiPlan.steps.length > 0 && (
        <section className="piano-live-notes-card">
          <div className="piano-plan-head">
            <div>
              <strong>Notes detectees</strong>
              <span>{geminiPlan.summary || `${geminiPlan.steps.length} notes`}</span>
            </div>
          </div>
          <div className="piano-step-list">
            {geminiPlan.steps.map((step: GeminiPianoPlanStep, index: number) => (
              <div key={`live-note-${index}-${step.key}`} className={`piano-step-chip ${currentPlanStepIndex === index && running ? 'active' : ''}`}>
                <strong>{step.key}</strong>
                <span>{handLabel(step.hand)} · {pianoFingerLabel(step.finger)}</span>
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="piano-toolbar">
        <button
          type="button"
          onClick={() => {
            if (running) {
              void stopSequence();
            } else {
              void startSequence();
            }
          }}
          disabled={!connected && !running}
        >
          {running ? 'Stop Piano' : geminiPlan ? 'Jouer les notes' : 'Start Piano'}
        </button>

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

        <label>
          Press (ms)
          <input
            type="number"
            min={40}
            max={2000}
            value={pressMs}
            onChange={(e) => setPressMs(clamp(Number(e.target.value) || 150, 40, 2000))}
          />
        </label>

        <label>
          Release (ms)
          <input
            type="number"
            min={20}
            max={2000}
            value={releaseMs}
            onChange={(e) => setReleaseMs(clamp(Number(e.target.value) || 110, 20, 2000))}
          />
        </label>
      </div>

      <div className="piano-hand-grid">
        {(['left', 'right'] as HandName[]).map((hand) => {
          const activeFinger = activeFingerByHand[hand];
          const fixedNotes = fixedNotesByHand[hand];
          const sideValues = fingerSideByHand[hand];
          return (
            <section key={`piano-hand-${hand}`} className="piano-hand-card">
              <div className="piano-hand-head">
                <div>
                  <strong>{handLabel(hand)}</strong>
                  <span>{enabledByHand[hand] ? 'Active dans la sequence' : 'Ignoree'}</span>
                </div>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={enabledByHand[hand]}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setEnabledByHand((prev) => ({ ...prev, [hand]: checked }));
                      if (!checked) {
                        void handleOpenHand(hand);
                      }
                    }}
                  />
                  Active
                </label>
              </div>

              <div className="piano-lane-grid">
                {PIANO_FINGERS.map((fingerIndex) => (
                  <div key={`piano-lane-${hand}-${fingerIndex}`} className={`piano-lane ${activeFinger === fingerIndex ? 'active' : ''}`}>
                    <strong>{fixedNotes[fingerIndex]}</strong>
                    <span>{fingerLabel(fingerIndex)} · {activeFinger === fingerIndex ? 'ferme' : 'repos'}</span>
                  </div>
                ))}
              </div>

              <div className="piano-finger-tune-grid">
                {PIANO_FINGERS.map((fingerIndex) => (
                  <div key={`piano-tune-${hand}-${fingerIndex}`} className="piano-finger-tune-row">
                    <div className="piano-finger-tune-head">
                      <strong>{fingerLabel(fingerIndex)}</strong>
                      <span>{sideValues[fingerIndex].toFixed(0)}°</span>
                    </div>
                    <input
                      className="piano-note-input"
                      type="text"
                      value={fixedNotes[fingerIndex]}
                      onChange={(e) => {
                        const value = noteRegexSafe(e.target.value);
                        setFixedNotesByHand((prev) => {
                          const next = [...prev[hand]] as [string, string, string];
                          next[fingerIndex] = value;
                          return { ...prev, [hand]: next };
                        });
                      }}
                      placeholder="C4"
                    />
                    <input
                      type="range"
                      min={-SIDE_LIMIT_DEG}
                      max={SIDE_LIMIT_DEG}
                      step={1}
                      value={sideValues[fingerIndex]}
                      onChange={(e) => {
                        const value = clamp(Number(e.target.value) || 0, -SIDE_LIMIT_DEG, SIDE_LIMIT_DEG);
                        setFingerSideByHand((prev) => {
                          const next = [...prev[hand]] as [number, number, number];
                          next[fingerIndex] = value;
                          return { ...prev, [hand]: next };
                        });
                      }}
                    />
                    <div className="piano-align-labels">
                      <span>Gauche</span>
                      <span>Droite</span>
                    </div>
                  </div>
                ))}
              </div>

              <div className="piano-manual-row">
                {PIANO_FINGERS.map((fingerIndex) => (
                  <button
                    key={`piano-test-${hand}-${fingerIndex}`}
                    type="button"
                    className="secondary"
                    onClick={() => {
                      void handleManualFinger(hand, fingerIndex);
                    }}
                    disabled={!connected}
                  >
                    {fixedNotes[fingerIndex]}
                  </button>
                ))}
                <button
                  type="button"
                  className="secondary"
                  onClick={() => {
                    void handleOpenHand(hand);
                  }}
                  disabled={!connected}
                >
                  Open
                </button>
              </div>

              <div className="inline-note">
                Chaque doigt reste fixe sur sa note. L'inclinaison gauche/droite est maintenant reglee doigt par doigt.
              </div>
            </section>
          );
        })}
      </div>

      <div className="piano-footer">
        <span>Step: {sequenceStep + 1}</span>
        <span>{activeNote ? `Note active: ${activeNote}` : '3 notes fixes par main'}</span>
        <span>Pouce garde en position ouverte</span>
      </div>
    </div>
  );
}
