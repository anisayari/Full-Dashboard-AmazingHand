export class PcmStreamPlayer {
  private context = new AudioContext({ sampleRate: 24_000 });
  private destination = this.context.createGain();
  private analyser = this.context.createAnalyser();
  private workletNode: AudioWorkletNode | null = null;
  private workletNodePromise: Promise<AudioWorkletNode> | null = null;
  private trailingByte: number | null = null;
  private levelLoopRaf: number | null = null;
  private meterUntil = 0;
  private readonly meterData = new Uint8Array(this.analyser.fftSize);
  private onLevel: ((level: number) => void) | null = null;

  constructor() {
    this.analyser.fftSize = 1024;
    this.analyser.smoothingTimeConstant = 0.74;
    this.destination.gain.value = 1;
    this.destination.connect(this.analyser);
    this.analyser.connect(this.context.destination);
  }

  async playBlob(blob: Blob, onLevel?: (level: number) => void): Promise<void> {
    const worklet = await this.ensureWorklet();
    if (this.context.state === 'suspended') {
      await this.context.resume();
    }

    const mime = String(blob.type || '').toLowerCase();
    if (mime.includes('wav') || mime.includes('wave')) {
      await this.playEncodedBuffer(await blob.arrayBuffer(), worklet, onLevel);
      return;
    }

    let bytes = new Uint8Array(await blob.arrayBuffer());
    if (this.trailingByte !== null) {
      const merged = new Uint8Array(bytes.length + 1);
      merged[0] = this.trailingByte;
      merged.set(bytes, 1);
      bytes = merged;
      this.trailingByte = null;
    }

    if (bytes.length % 2 !== 0) {
      this.trailingByte = bytes[bytes.length - 1] ?? null;
      bytes = bytes.subarray(0, bytes.length - 1);
    }

    const sampleCount = Math.floor(bytes.length / 2);
    if (!sampleCount) {
      return;
    }

    const floats = new Float32Array(sampleCount);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < sampleCount; i += 1) {
      floats[i] = view.getInt16(i * 2, true) / 32768;
    }

    this.enqueueFloats(worklet, floats, parseSampleRateFromMime(blob.type), onLevel);
  }

  reset(): void {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'interrupt' });
    }
    this.trailingByte = null;
    this.meterUntil = this.context.currentTime;
    if (this.levelLoopRaf !== null) {
      window.cancelAnimationFrame(this.levelLoopRaf);
      this.levelLoopRaf = null;
    }
    if (this.onLevel) {
      this.onLevel(0);
    }
  }

  async dispose(): Promise<void> {
    this.reset();
    const pending = this.workletNodePromise;
    this.workletNodePromise = null;
    if (this.workletNode) {
      this.workletNode.disconnect();
      this.workletNode.port.close();
      this.workletNode = null;
    } else if (pending) {
      try {
        const worklet = await pending;
        worklet.disconnect();
        worklet.port.close();
      } catch {
        // Ignore unfinished worklet init.
      }
    }
    await this.context.close();
  }

  private async ensureWorklet(): Promise<AudioWorkletNode> {
    if (this.workletNode) {
      return this.workletNode;
    }
    if (!this.workletNodePromise) {
      this.workletNodePromise = (async () => {
        await this.context.audioWorklet.addModule(resolveWorkletUrl('playback.worklet.js'));
        const worklet = new AudioWorkletNode(this.context, 'ah-pcm-playback-processor', {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
        });
        worklet.connect(this.destination);
        this.workletNode = worklet;
        return worklet;
      })();
    }
    return this.workletNodePromise;
  }

  private async playEncodedBuffer(
    data: ArrayBuffer,
    worklet: AudioWorkletNode,
    onLevel?: (level: number) => void,
  ): Promise<void> {
    const decoded = await this.context.decodeAudioData(data.slice(0));
    const mono = new Float32Array(decoded.length);
    for (let channel = 0; channel < decoded.numberOfChannels; channel += 1) {
      const input = decoded.getChannelData(channel);
      for (let i = 0; i < input.length; i += 1) {
        mono[i] += input[i] / decoded.numberOfChannels;
      }
    }
    this.enqueueFloats(worklet, mono, decoded.sampleRate, onLevel);
  }

  private enqueueFloats(
    worklet: AudioWorkletNode,
    audio: Float32Array,
    sourceSampleRate: number,
    onLevel?: (level: number) => void,
  ): void {
    const prepared = resampleFloat32(audio, sourceSampleRate, this.context.sampleRate);
    if (prepared.length === 0) {
      return;
    }

    worklet.port.postMessage({ type: 'enqueue', audio: prepared }, [prepared.buffer]);
    if (onLevel) {
      this.onLevel = onLevel;
      this.meterUntil = Math.max(
        this.meterUntil,
        this.context.currentTime + prepared.length / this.context.sampleRate + 0.08,
      );
      this.ensureLevelLoop();
    }
  }

  private ensureLevelLoop(): void {
    if (this.levelLoopRaf !== null) {
      return;
    }

    const loop = () => {
      if (!this.onLevel) {
        this.levelLoopRaf = null;
        return;
      }

      this.analyser.getByteTimeDomainData(this.meterData);
      let sum = 0;
      for (let i = 0; i < this.meterData.length; i += 1) {
        const centered = ((this.meterData[i] ?? 128) - 128) / 128;
        sum += centered * centered;
      }
      const rms = Math.sqrt(sum / this.meterData.length);
      this.onLevel(Math.min(1, rms * 4.2));

      if (this.context.currentTime < this.meterUntil + 0.06) {
        this.levelLoopRaf = window.requestAnimationFrame(loop);
        return;
      }

      this.onLevel(0);
      this.levelLoopRaf = null;
    };

    this.levelLoopRaf = window.requestAnimationFrame(loop);
  }
}

function parseSampleRateFromMime(mimeType: string): number {
  const match = /rate=(\d+)/i.exec(String(mimeType || ''));
  const rate = match ? Number(match[1]) : 24_000;
  return Number.isFinite(rate) && rate > 1000 ? rate : 24_000;
}

function resolveWorkletUrl(filename: string): string {
  const base = import.meta.env.BASE_URL || '/';
  return new URL(`${base.replace(/\/?$/, '/')}audio-processors/${filename}`, window.location.origin).toString();
}

function resampleFloat32(
  input: Float32Array,
  sourceSampleRate: number,
  targetSampleRate: number,
): Float32Array {
  if (input.length === 0 || sourceSampleRate === targetSampleRate) {
    const copy = new Float32Array(input.length);
    copy.set(input);
    return copy;
  }

  const ratio = targetSampleRate / sourceSampleRate;
  const targetLength = Math.max(1, Math.round(input.length * ratio));
  const output = new Float32Array(targetLength);
  for (let i = 0; i < targetLength; i += 1) {
    const position = i / ratio;
    const index = Math.floor(position);
    const nextIndex = Math.min(input.length - 1, index + 1);
    const blend = position - index;
    const first = input[index] ?? 0;
    const second = input[nextIndex] ?? first;
    output[i] = first + (second - first) * blend;
  }
  return output;
}
