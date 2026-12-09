// Energy-based voice activity detector. Feed it frames; it says when an utterance starts and ends.
// Adaptive noise floor so a fan or a quiet room both work. Pure logic, testable.
export class Vad {
  constructor({ frameMs = 20, startMs = 100, endMs = 620, minRms = 0.012, ratio = 2.8, maxMs = 60000 } = {}) {
    Object.assign(this, { frameMs, startMs, endMs, minRms, ratio, maxMs });
    this.floor = 0.001; this.run = 0; this.quiet = 0; this.active = false; this.total = 0;
  }
  // returns "start" | "end" | null
  push(rms) {
    const startThreshold=Math.max(this.minRms,this.floor*this.ratio);
    // A stronger onset is required to open the gate; softer syllables can continue the turn.
    const releaseThreshold=Math.max(this.minRms*.55,this.floor*1.6);
    const loud = rms > (this.active ? releaseThreshold : startThreshold);
    if (!this.active) {
      if (!loud) this.floor = 0.95 * this.floor + 0.05 * rms;      // learn the room only while idle
      this.run = loud ? this.run + this.frameMs : 0;
      if (this.run >= this.startMs) { this.active = true; this.quiet = 0; this.total = 0; return "start"; }
      return null;
    }
    this.total += this.frameMs;
    this.quiet = loud ? 0 : this.quiet + this.frameMs;
    if (this.quiet >= this.endMs || this.total >= this.maxMs) { this.active = false; this.run = 0; return "end"; }
    return null;
  }
}

export function rms(frame) {
  let s = 0; for (let i = 0; i < frame.length; i++) s += frame[i] * frame[i];
  return Math.sqrt(s / Math.max(1, frame.length));
}
