import { SpeechQueue } from "./queue.js";

let audio = null;
let pending = null;
let audioUrl = null;
const prepared = new Map();

function cancelSpeech() {
  window.speechSynthesis?.cancel();
  pending?.abort();
  pending = null;
  for (const job of prepared.values()) job.controller.abort();
  prepared.clear();
  if (audio) { audio.pause(); audio.onended = audio.onerror = null; audio = null; }
  if (audioUrl) { URL.revokeObjectURL(audioUrl); audioUrl = null; }
}

function prepare(text, signal) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (signal?.aborted) controller.abort();
  else signal?.addEventListener("abort", abort, { once: true });
  const promise = fetch("/api/audio/speak", { method: "POST", signal: controller.signal,
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) })
    .then((response) => {
      if (!response.ok) throw new Error("Speech unavailable");
      return response.blob();
    }).finally(() => signal?.removeEventListener("abort", abort));
  // A prefetched sentence may be cancelled before playback takes ownership.
  promise.catch(() => {});
  return { controller, promise };
}

export function discardPreparedSpeech() {
  for (const job of prepared.values()) job.controller.abort();
  prepared.clear();
}

export function prefetchSpeech(text, signal) {
  if (!text || prepared.has(text) || prepared.size >= 2) return;
  prepared.set(text, prepare(text, signal));
}

async function browserSpeak(text, done) {
  const job = prepared.get(text) || prepare(text);
  prepared.delete(text);
  pending = job.controller;
  try {
    const blob = await job.promise;
    if (job.controller.signal.aborted) return;
    pending = null;
    audioUrl = URL.createObjectURL(blob);
    audio = new Audio(audioUrl);
    const ended = (result) => {
      speaker.lastSpoken={text,at:Date.now()};
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      audio = null; audioUrl = null;
      done(result);
    };
    audio.onended = () => ended();
    audio.onerror = () => ended("error");
    if (speaker.current) speaker.current.started = true;
    await audio.play();
    speaker.lastSpoken={text,at:Date.now()};
  } catch (error) {
    if (error.name === "AbortError") { done("error"); return; }
    if (error.name !== "AbortError") {
      window.dispatchEvent(new CustomEvent("jarvis-speech-error", { detail: "Voice playback could not start. Use Test voice to enable audio." }));
      done("error");
    }
  }
}

export const speaker = new SpeechQueue({
  speak: (text, done) => (window.__jarvisSpeak || browserSpeak)(text, done),
  cancel: cancelSpeech,
});

export async function sayCorrection(fix) {
  if (!fix) return;
  try {
    const response = await fetch("/api/audio/correction", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fix }) });
    if (!response.ok) return;
    const { say } = await response.json();
    if (say) speaker.say(say, { priority: 1, ttlMs: 1500, key: "correction" });
  } catch { /* The correction remains visible if audio is unavailable. */ }
}
