class AhAudioCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bufferSize = 2048;
    this.buffer = new Float32Array(this.bufferSize);
    this.bufferIndex = 0;

    this.port.onmessage = (event) => {
      if (event.data?.type === 'flush') {
        this.flush();
      }
    };
  }

  flush() {
    if (this.bufferIndex <= 0) {
      return;
    }
    const chunk = this.buffer.slice(0, this.bufferIndex);
    this.port.postMessage({ type: 'audio', data: chunk }, [chunk.buffer]);
    this.bufferIndex = 0;
  }

  process(inputs) {
    const input = inputs[0];
    const channel = input?.[0];
    if (!channel || channel.length === 0) {
      return true;
    }

    let offset = 0;
    while (offset < channel.length) {
      const remaining = this.bufferSize - this.bufferIndex;
      const copyLength = Math.min(remaining, channel.length - offset);
      this.buffer.set(channel.subarray(offset, offset + copyLength), this.bufferIndex);
      this.bufferIndex += copyLength;
      offset += copyLength;

      if (this.bufferIndex >= this.bufferSize) {
        const chunk = this.buffer.slice(0, this.bufferSize);
        this.port.postMessage({ type: 'audio', data: chunk }, [chunk.buffer]);
        this.bufferIndex = 0;
      }
    }

    return true;
  }
}

registerProcessor('ah-audio-capture-processor', AhAudioCaptureProcessor);
