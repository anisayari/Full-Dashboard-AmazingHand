export interface StartRealtimeMicOptions {
  deviceId?: string;
  autoGainControl?: boolean;
  noiseSuppression?: boolean;
  echoCancellation?: boolean;
  sampleRate?: number;
}

export class RealtimeMicStream {
  private stream: MediaStream | null = null;
  private context: AudioContext | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private analyser: AnalyserNode | null = null;
  private worklet: AudioWorkletNode | null = null;
  private muteGain: GainNode | null = null;
  private levelLoopRaf: number | null = null;
  private targetSampleRate = 16_000;
  private resampleTail: Float32Array<ArrayBufferLike> = new Float32Array(0);
  private resampleOffset = 0;

  constructor(
    private readonly onChunk: (audio: Blob) => void,
    private readonly onLevel: (level: number) => void,
  ) {}

  async start(options?: StartRealtimeMicOptions): Promise<void> {
    if (this.stream || this.context) {
      return;
    }

    if (!window.isSecureContext) {
      throw new Error('Microphone bloque: ouvre ce lien en HTTPS ou sur localhost.');
    }
    if (typeof AudioWorkletNode === 'undefined') {
      throw new Error('AudioWorklet non supporte sur ce navigateur.');
    }

    this.targetSampleRate = sanitizeSampleRate(options?.sampleRate);
    this.resampleTail = new Float32Array(0);
    this.resampleOffset = 0;

    const constraints: MediaTrackConstraints = {
      autoGainControl: options?.autoGainControl ?? true,
      noiseSuppression: options?.noiseSuppression ?? true,
      echoCancellation: options?.echoCancellation ?? true,
      channelCount: 1,
    };
    if (options?.deviceId && options.deviceId !== 'default') {
      constraints.deviceId = { exact: options.deviceId };
    }

    const stream = await navigator.mediaDevices.getUserMedia({ audio: constraints, video: false });
    const context = new AudioContext({ sampleRate: this.targetSampleRate });
    if (context.state === 'suspended') {
      await context.resume();
    }
    await context.audioWorklet.addModule(resolveWorkletUrl('capture.worklet.js'));

    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.78;

    const worklet = new AudioWorkletNode(context, 'ah-audio-capture-processor');
    const muteGain = context.createGain();
    muteGain.gain.value = 0;

    source.connect(analyser);
    source.connect(worklet);
    worklet.connect(muteGain);
    muteGain.connect(context.destination);

    worklet.port.onmessage = (event) => {
      if (event.data?.type !== 'audio' || !(event.data.data instanceof Float32Array)) {
        return;
      }
      const normalized = normalizeInputChunk(
        event.data.data,
        context.sampleRate,
        this.targetSampleRate,
        {
          getTail: () => this.resampleTail,
          setTail: (value) => {
            this.resampleTail = value;
          },
          getOffset: () => this.resampleOffset,
          setOffset: (value) => {
            this.resampleOffset = value;
          },
        },
      );
      if (!normalized || normalized.length === 0) {
        return;
      }
      const pcmBuffer = float32ToPcm16Buffer(normalized);
      this.onChunk(new Blob([pcmBuffer], { type: `audio/pcm;rate=${this.targetSampleRate}` }));
    };

    this.stream = stream;
    this.context = context;
    this.source = source;
    this.analyser = analyser;
    this.worklet = worklet;
    this.muteGain = muteGain;
    this.startLevelLoop();
  }

  async stop(): Promise<void> {
    this.stopLevelLoop();
    this.onLevel(0);
    this.resampleTail = new Float32Array(0);
    this.resampleOffset = 0;

    if (this.worklet) {
      try {
        this.worklet.port.postMessage({ type: 'flush' });
      } catch {
        // Ignore flush errors during teardown.
      }
      this.worklet.port.onmessage = null;
      this.worklet.disconnect();
      this.worklet.port.close();
      this.worklet = null;
    }

    if (this.muteGain) {
      this.muteGain.disconnect();
      this.muteGain = null;
    }

    if (this.analyser) {
      this.analyser.disconnect();
      this.analyser = null;
    }

    if (this.source) {
      this.source.disconnect();
      this.source = null;
    }

    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }

    if (this.context) {
      await this.context.close();
      this.context = null;
    }
  }

  private startLevelLoop(): void {
    if (!this.analyser) {
      return;
    }

    const buffer = new Uint8Array(this.analyser.fftSize);
    const loop = () => {
      if (!this.analyser) {
        this.levelLoopRaf = null;
        return;
      }

      this.analyser.getByteTimeDomainData(buffer);
      let sum = 0;
      for (let i = 0; i < buffer.length; i += 1) {
        const centered = ((buffer[i] ?? 128) - 128) / 128;
        sum += centered * centered;
      }
      this.onLevel(Math.min(1, Math.sqrt(sum / buffer.length) * 7));
      this.levelLoopRaf = window.requestAnimationFrame(loop);
    };

    this.levelLoopRaf = window.requestAnimationFrame(loop);
  }

  private stopLevelLoop(): void {
    if (this.levelLoopRaf !== null) {
      window.cancelAnimationFrame(this.levelLoopRaf);
      this.levelLoopRaf = null;
    }
  }
}

function sanitizeSampleRate(value: number | undefined): number {
  const rate = Number(value);
  if (Number.isFinite(rate) && rate >= 8_000 && rate <= 48_000) {
    return Math.round(rate);
  }
  return 16_000;
}

function resolveWorkletUrl(filename: string): string {
  const base = import.meta.env.BASE_URL || '/';
  return new URL(`${base.replace(/\/?$/, '/')}audio-processors/${filename}`, window.location.origin).toString();
}

function float32ToPcm16Buffer(input: Float32Array<ArrayBufferLike>): ArrayBuffer {
  const output = new Int16Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, input[i] ?? 0));
    output[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  const buffer = new ArrayBuffer(output.byteLength);
  new Int16Array(buffer).set(output);
  return buffer;
}

interface ResampleState {
  getTail: () => Float32Array;
  setTail: (value: Float32Array) => void;
  getOffset: () => number;
  setOffset: (value: number) => void;
}

function normalizeInputChunk(
  input: Float32Array<ArrayBufferLike>,
  sourceRate: number,
  targetRate: number,
  state: ResampleState,
): Float32Array | null {
  if (input.length === 0) {
    return null;
  }

  if (sourceRate === targetRate) {
    return copyFloat32(input);
  }

  const merged = mergeFloat32(state.getTail(), input);
  if (merged.length < 2) {
    state.setTail(merged);
    return null;
  }

  const step = sourceRate / targetRate;
  if (!Number.isFinite(step) || step <= 0) {
    state.setTail(new Float32Array(0));
    state.setOffset(0);
    return copyFloat32(input);
  }

  const output: number[] = [];
  let position = state.getOffset();
  while (position + 1 < merged.length) {
    const index = Math.floor(position);
    const nextIndex = Math.min(index + 1, merged.length - 1);
    const ratio = position - index;
    const first = merged[index] ?? 0;
    const second = merged[nextIndex] ?? first;
    output.push(first + (second - first) * ratio);
    position += step;
  }

  const consumed = Math.floor(position);
  state.setTail(copyFloat32(merged.subarray(consumed)));
  state.setOffset(position - consumed);

  return output.length > 0 ? Float32Array.from(output) : null;
}

function mergeFloat32(
  left: Float32Array<ArrayBufferLike>,
  right: Float32Array<ArrayBufferLike>,
): Float32Array {
  if (left.length === 0) {
    return copyFloat32(right);
  }
  const merged = new Float32Array(left.length + right.length);
  merged.set(left, 0);
  merged.set(right, left.length);
  return merged;
}

function copyFloat32(input: Float32Array<ArrayBufferLike>): Float32Array {
  const copy = new Float32Array(input.length);
  copy.set(input);
  return copy;
}
