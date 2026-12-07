// Mic capture: getUserMedia -> AudioWorklet frames -> 16 kHz WAV per utterance.
// Two modes: "manual" (you press Start and Done) and "auto" (voice detection ends the clip).
// Browser-only (not covered by node tests); the pieces it uses (vad.js, wav.js) are.
import { Vad, rms } from "./vad.js";
import { downsample, encodeWav } from "./wav.js";

const WORKLET = `class P extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}
registerProcessor("pcm-tap",P)`;

export class Recorder {
  // onStart: clip began (use to barge in). onUtterance(blob): finished clip. onLevel(rms): meter.
  constructor({ onStart, onUtterance, onLevel, onError, isSpeaking, mode = "manual" } = {}) {
    Object.assign(this, { onStart, onUtterance, onLevel, onError, isSpeaking, mode });
    this.ctx = null; this.stream = null; this.node = null;
    this.rec = false; this.chunks = []; this.pre = [];
  }

  async start() {
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    } catch (e) {
      this.onError?.(e.name === "NotAllowedError" ? "Microphone permission was blocked." : `Microphone error: ${e.message}`);
      return false;
    }
    this.ctx = new AudioContext();
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await this.ctx.audioWorklet.addModule(url);
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "pcm-tap");
    src.connect(this.node);
    const frameLen = Math.round(this.ctx.sampleRate * 0.02), vad = new Vad(), PRE = 10;
    let carry = new Float32Array(0);
    this.node.port.onmessage = (ev) => {
      const data = ev.data, merged = new Float32Array(carry.length + data.length);
      merged.set(carry); merged.set(data, carry.length);
      let o = 0;
      for (; o + frameLen <= merged.length; o += frameLen) {
        const f = merged.slice(o, o + frameLen), level = rms(f);
        this.onLevel?.(level);
        if (this.mode === "auto") {
          // While Jarvis is talking, only a clearly louder voice counts as an interruption.
          vad.minRms = this.isSpeaking?.() && !vad.active ? 0.06 : 0.012;
          const e = vad.push(level);
          if (e === "start") { this.rec = true; this.chunks = this.pre.splice(0); this.onStart?.(); }
          if (this.rec) this.chunks.push(f); else { this.pre.push(f); if (this.pre.length > PRE) this.pre.shift(); }
          if (e === "end") this.finish();
        } else if (this.rec) this.chunks.push(f);
      }
      carry = merged.slice(o);
    };
    return true;
  }

  begin() {                       // manual: the Start button
    if (!this.ctx || this.rec) return;
    this.rec = true; this.chunks = []; this.onStart?.();
  }

  finish() {                      // manual: the Done button (also used by auto when voice detection ends)
    if (!this.rec) return;
    this.rec = false;
    const all = new Float32Array(this.chunks.reduce((n, c) => n + c.length, 0));
    let p = 0; for (const c of this.chunks) { all.set(c, p); p += c.length; }
    this.chunks = [];
    if (all.length < this.ctx.sampleRate * 0.3) return;      // under 0.3 s: an accidental tap
    this.onUtterance?.(encodeWav(downsample(all, this.ctx.sampleRate, 16000), 16000));
  }

  stop() {
    this.rec = false;
    this.node?.disconnect(); this.stream?.getTracks().forEach((t) => t.stop()); this.ctx?.close();
    this.ctx = this.stream = this.node = null;
  }
}
