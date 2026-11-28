// Mengubah audio mikrofon (44,1 / 48 kHz) menjadi 16 kHz mono int16, dikirim ke halaman tiap 100 ms.
class Downsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.acc = 0; this.cnt = 0; this.phase = 0;
    this.out = new Int16Array(1600); this.n = 0; this.sq = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i]; this.cnt++; this.phase += 1;
      if (this.phase >= this.ratio) {                 // rata-rata sampel = low-pass sederhana sebelum downsample
        const v = Math.max(-1, Math.min(1, this.acc / this.cnt));
        this.acc = 0; this.cnt = 0; this.phase -= this.ratio;
        this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
        this.sq += v * v;
        if (this.n === this.out.length) {
          this.port.postMessage({ pcm: this.out.buffer, rms: Math.sqrt(this.sq / this.n) }, [this.out.buffer]);
          this.out = new Int16Array(1600); this.n = 0; this.sq = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("downsampler", Downsampler);
