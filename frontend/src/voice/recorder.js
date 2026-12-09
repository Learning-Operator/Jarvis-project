// Mic capture: getUserMedia -> AudioWorklet frames -> 16 kHz WAV per utterance.
// Two modes: "manual" (you press Start and Done) and "auto" (voice detection ends the clip).
// Browser-only (not covered by node tests); the pieces it uses (vad.js, wav.js) are.
import { watchMicrophone } from "./mic-health.js";
import { Vad, rms } from "./vad.js";
import { downsample, encodeWav } from "./wav.js";

const WORKLET = `class P extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}
registerProcessor("pcm-tap",P)`;

export class Recorder {
  // onStart: clip began (use to barge in). onUtterance(blob): finished clip. onLevel(rms): meter.
  constructor({ onStart, onUtterance, onLevel, onError, onDiscard, isSpeaking, canStart, getThreshold, onGateChange, onCalibrated, onConnectionChange, onDisconnected, mode = "manual" } = {}) {
    Object.assign(this, { onStart, onUtterance, onLevel, onError, onDiscard, isSpeaking, canStart, getThreshold, onGateChange, onCalibrated, onConnectionChange, onDisconnected, mode });
    this.ctx = null; this.stream = null; this.node = null;
    this.rec = false; this.chunks = []; this.pre = [];
  }

  async start() {
    const generation = (this.generation || 0) + 1;
    this.generation = generation;
    let timer;
    try {
      // Resume synchronously from the microphone button's gesture, before the
      // permission await loses Safari/WebKit's audio activation window.
      this.ctx = new AudioContext();
      const resumed = this.ctx.resume();
      const acquiring = navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false }
      }).then((stream) => {
        if (generation !== this.generation) {
          stream.getTracks().forEach((track) => track.stop());
          throw new Error("Microphone request cancelled.");
        }
        return stream;
      });
      this.stream = await Promise.race([acquiring, new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("Microphone access timed out. Allow microphone access for this page in your browser and macOS settings, then try again.")), 12000);
      })]);
      clearTimeout(timer);
      await Promise.race([resumed, new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("Audio could not start. Press Microphone on again to activate it.")), 4000);
      })]);
      clearTimeout(timer);
      if (generation !== this.generation) return false;
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
      try { await this.ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
      const src = this.ctx.createMediaStreamSource(this.stream);
      this.node = new AudioWorkletNode(this.ctx, "pcm-tap");
      // Reduce desk rumble and high-frequency hiss before voice detection.
      this.highpass=this.ctx.createBiquadFilter();this.highpass.type="highpass";this.highpass.frequency.value=100;
      this.lowpass=this.ctx.createBiquadFilter();this.lowpass.type="lowpass";this.lowpass.frequency.value=5000;
      src.connect(this.highpass);this.highpass.connect(this.lowpass);this.lowpass.connect(this.node);
      // Keep the worklet in the active audio graph without playing microphone audio.
      this.silent = this.ctx.createGain();
      this.silent.gain.value = 0;
      this.node.connect(this.silent);
      this.silent.connect(this.ctx.destination);
      const frameLen = Math.round(this.ctx.sampleRate * 0.02), vad = new Vad(), PRE = 25;
      this.vad=vad;
      let carry = new Float32Array(0),lastMeter=0;
      this.lastAudioAt=Date.now();
      this.stopHealth=watchMicrophone({context:this.ctx,track:this.stream.getAudioTracks()[0],node:this.node,
        lastAudioAt:()=>this.lastAudioAt,onState:this.onConnectionChange,onDisconnected:this.onDisconnected});
      this.node.port.onmessage = (ev) => {
        this.lastAudioAt=Date.now();
        const data = ev.data, merged = new Float32Array(carry.length + data.length);
        merged.set(carry); merged.set(data, carry.length);
        let o = 0;
        for (; o + frameLen <= merged.length; o += frameLen) {
          const f = merged.slice(o, o + frameLen), level = rms(f);
          const now=performance.now();
          const configured=Number(this.getThreshold?.());
          const base=Number.isFinite(configured) && configured>0 ? Math.max(.002,Math.min(.08,configured)) : .012;
          const speaking=this.isSpeaking?.();
          vad.minRms=speaking && !vad.active ? Math.max(base*1.35,.015) : base;
          const threshold=Math.max(vad.minRms,vad.floor*vad.ratio);
          if (now-lastMeter>=100) {
            lastMeter=now;this.onLevel?.(level);
            this.onGateChange?.({threshold,floor:vad.floor,open:this.rec,calibrating:Boolean(this.calibrationUntil)});
          }
          if (this.calibrationUntil) {
            this.calibrationSamples.push(level);
            if (now>=this.calibrationUntil) {
              const samples=this.calibrationSamples.sort((a,b) => a-b);
              vad.floor=Math.max(.0003,samples[Math.floor(samples.length*.25)] || .001);
              vad.run=0;vad.quiet=0;vad.active=false;
              this.calibrationUntil=0;this.pre=[];
              this.onCalibrated?.();
            }
            continue;
          }
          if (this.mode === "auto") {
            if (!this.rec && this.canStart && !this.canStart()) continue;
            const e = vad.push(level);
            if (e === "start") { this.clipThreshold=threshold;this.rec = true; this.chunks = this.pre.splice(0); this.onStart?.(); }
            if (this.rec) this.chunks.push(f); else { this.pre.push(f); if (this.pre.length > PRE) this.pre.shift(); }
            if (e === "end") this.finish();
          } else if (this.rec) this.chunks.push(f);
        }
        carry = merged.slice(o);
      };
      return true;
    } catch (error) {
      clearTimeout(timer);
      const cancelled = generation !== this.generation;
      this.stop();
      if (!cancelled) this.onError?.(error.name === "NotAllowedError" ? "Microphone permission was blocked. Allow it in the browser and macOS settings." : `Could not start audio: ${error.message}`);
      return false;
    }
  }

  calibrateNoise() {
    if (!this.ctx || this.rec) return false;
    this.calibrationSamples=[];this.calibrationUntil=performance.now()+1200;
    this.pre=[];
    if (this.vad) {this.vad.run=0;this.vad.active=false;}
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
    const rate=this.ctx.sampleRate,block=Math.max(1,Math.round(rate*.02));
    let energy=0,peak=0,voiced=0,strong=0;
    for (let i=0;i<all.length;i+=block) {
      let sum=0;const end=Math.min(all.length,i+block);
      for (let j=i;j<end;j++) {sum+=all[j]*all[j];peak=Math.max(peak,Math.abs(all[j]));}
      energy+=sum;
      const level=Math.sqrt(sum/Math.max(1,end-i));
      if (level>=.0035) voiced+=end-i;
      if (level>=Math.max(.0035,(this.clipThreshold || .004)*.7)) strong+=end-i;
    }
    if (all.length<rate*.3 || (this.mode==="auto" && strong<rate*.12) || voiced<rate*.12 || peak<.008 || Math.sqrt(energy/Math.max(1,all.length))<.0015) {
      this.onDiscard?.();return;
    }
    this.onUtterance?.(encodeWav(downsample(all, this.ctx.sampleRate, 16000), 16000));
  }

  resume() { return this.ctx?.resume(); }

  stop() {
    this.stopHealth?.();this.stopHealth=null;
    this.generation = (this.generation || 0) + 1;
    this.rec = false;this.calibrationUntil=0;this.calibrationSamples=[];
    this.node?.disconnect(); this.highpass?.disconnect();this.lowpass?.disconnect();this.silent?.disconnect(); this.stream?.getTracks().forEach((t) => t.stop()); if(this.ctx && this.ctx.state!=="closed") void this.ctx.close().catch(()=>{});
    this.ctx = this.stream = this.node = null;
  }
}
