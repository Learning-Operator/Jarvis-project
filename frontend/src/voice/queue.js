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
  }

  // opts: priority (0 normal, 1 urgent), ttlMs (drop if not started within this), key (supersede same key)
  say(text, { priority = 0, ttlMs = 8000, key = null } = {}) {
    if (!text) return;
    if (key) this.items = this.items.filter((i) => i.key !== key);
    if (this.current && key && this.current.key === key) this._stopCurrent();
    this.items.push({ text, priority, key, expires: this.now() + ttlMs });
    this.items.sort((a, b) => b.priority - a.priority);   // stable: FIFO within a priority
    if (this.current && priority > this.current.priority) this._stopCurrent();
    this._next();
  }

  bargeIn() {                  // user started talking: be quiet, forget the backlog
    this.items = [];
    this._stopCurrent();
  }

  get speaking() { return !!this.current; }

  _stopCurrent() {
    if (!this.current) return;
    this.current = null;
    this.cancelFn();
  }

  _next() {
    if (this.current) return;
    const t = this.now();
    this.items = this.items.filter((i) => i.expires > t);   // stale corrections are worse than silence
    const item = this.items.shift();
    if (!item) return;
    this.current = item;
    this.speakFn(item.text, () => {
      if (this.current === item) { this.current = null; this._next(); }
    });
  }
}
