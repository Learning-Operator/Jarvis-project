// Speech queue: pure logic, no browser APIs, so it can be tested with node.
// Rules: urgent speech cuts in, stale corrections are dropped, a newer item with the same key replaces
// an older one, and barge-in (the user talking) stops everything and clears what was waiting.
export class SpeechQueue {
  constructor({ speak, cancel, now = () => Date.now() }) {
    this.speakFn = speak;      // (text, done) => void ; calls done() when finished/cancelled
    this.cancelFn = cancel;    // () => void
    this.now = now;
    this.items = [];
    this.current = null;
    this.groups = new Map();
  }

  // opts: priority (0 normal, 1 urgent), ttlMs (drop if not started within this), key (supersede same key)
  say(text, { priority = 0, ttlMs = 8000, key = null, onEnd = null, onCancel = null, channel = null, group = null } = {}) {
    if (!text) return;
    if (channel && this.groups.has(channel) && this.groups.get(channel) !== group) return;
    if (key) this.items = this.items.filter((i) => i.key !== key);
    if (this.current && key && this.current.key === key) this._stopCurrent();
    this.items.push({ text, priority, key, onEnd, onCancel, channel, group, started:false, expires: this.now() + ttlMs });
    this.items.sort((a, b) => b.priority - a.priority);   // stable: FIFO within a priority
    if (this.current && priority > this.current.priority) this._stopCurrent();
    this._next();
  }

  supersede(channel,group) {
    this.groups.set(channel,group);
    const removed = this.items.filter((item) => item.channel === channel && item.group !== group);
    this.items = this.items.filter((item) => item.channel !== channel || item.group === group);
    removed.forEach((item) => item.onCancel?.("superseded"));
    // Finish an audible sentence; cancel obsolete audio that has not started playing.
    if (this.current?.channel === channel && this.current.group !== group && !this.current.started) {
      this._stopCurrent();
      this._next();
    }
  }

  bargeIn() {                  // user started talking: be quiet, forget the backlog
    const waiting = this.items;
    this.items = [];
    waiting.forEach((item) => item.onCancel?.("interrupted"));
    this._stopCurrent();
  }

  get speaking() { return !!this.current; }

  _stopCurrent() {
    if (!this.current) return;
    const item = this.current;
    this.current = null;
    this.cancelFn();
    item.onCancel?.("interrupted");
  }

  _next() {
    if (this.current) return;
    const t = this.now();
    this.items = this.items.filter((i) => i.expires > t);   // stale corrections are worse than silence
    const item = this.items.shift();
    if (!item) return;
    this.current = item;
    this.speakFn(item.text, (result) => {
      if (this.current === item) {
        this.current = null;
        if (result === "error") item.onCancel?.("error");
        else item.onEnd?.();
        this._next();
      }
    });
  }
}
