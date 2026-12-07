// Speaks through the browser's SpeechSynthesis, wrapped in the SpeechQueue (priority, staleness, barge-in).
import { SpeechQueue } from "./queue.js";

function browserSpeak(text, done) {
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 1.1; u.onend = u.onerror = () => done();
  speechSynthesis.speak(u);
}

export const speaker = new SpeechQueue({
  speak: (t, d) => (window.__jarvisSpeak || browserSpeak)(t, d),   // tests inject window.__jarvisSpeak
  cancel: () => speechSynthesis.cancel(),
});

// Spoken correction: urgent, replaces any earlier correction, dropped if it can't start within 6 s.
export async function sayCorrection(fix) {
  if (!fix) return;
  try {
    const r = await fetch("/api/audio/correction", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fix }) });
    const { say } = await r.json();
    if (say) speaker.say(say, { priority: 1, ttlMs: 6000, key: "fix" });
  } catch { /* a missed spoken fix is fine; it is still on screen */ }
}
