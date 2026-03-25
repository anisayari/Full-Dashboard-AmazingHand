class AhPcmPlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.current = null;
    this.currentOffset = 0;

    this.port.onmessage = (event) => {
      const payload = event.data;
      if (payload === 'interrupt' || payload?.type === 'interrupt') {
        this.queue = [];
        this.current = null;
        this.currentOffset = 0;
        return;
      }

      const audio = payload instanceof Float32Array
        ? payload
        : payload?.audio instanceof Float32Array
          ? payload.audio
          : null;

      if (audio && audio.length > 0) {
        this.queue.push(audio);
      }
    };
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) {
      return true;
    }

    const channel = output[0];
    let outputOffset = 0;

    while (outputOffset < channel.length) {
      if (!this.current) {
        this.current = this.queue.shift() || null;
        this.currentOffset = 0;
      }

      if (!this.current) {
        break;
      }

      const remainingOutput = channel.length - outputOffset;
      const remainingInput = this.current.length - this.currentOffset;
      const copyLength = Math.min(remainingOutput, remainingInput);

      channel.set(this.current.subarray(this.currentOffset, this.currentOffset + copyLength), outputOffset);
      outputOffset += copyLength;
      this.currentOffset += copyLength;

      if (this.currentOffset >= this.current.length) {
        this.current = null;
        this.currentOffset = 0;
      }
    }

    if (outputOffset < channel.length) {
      channel.fill(0, outputOffset);
    }

    return true;
  }
}

registerProcessor('ah-pcm-playback-processor', AhPcmPlaybackProcessor);
