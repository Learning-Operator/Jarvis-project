// Logic for the live guidance panel: talking to /api/loop and turning the loop's events into
// what the page shows and says. Plain JavaScript so it can be tested without a browser.

const readJson = (response) => response.json().catch(() => ({}));

async function call(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Cannot reach the Jarvis server. Is `python3 server.py` running?");
  }
  const data = await readJson(response);
  if (!response.ok) {
    const error = new Error(data.error || `The server answered ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  return data;
}

const sessionUrl = (id, action) => `/api/loop/sessions/${encodeURIComponent(id)}${action ? `/${action}` : ""}`;

export async function fetchLiveStatus() {
  try {
    return await call("/api/loop/status");
  } catch (err) {
    return { ready: false, message: err.message };
  }
}

export function startSession(plan) {
  return call("/api/loop/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ plan }),
  });
}

export function sendFrame(id, blob, lookNow = false) {
  const form = new FormData();
  form.append("frame", blob, "frame.jpg");
  if (lookNow) form.append("check", "1");
  return call(sessionUrl(id, "frame"), { method: "POST", body: form });
}

export function sendText(id, text) {
  return call(sessionUrl(id, "say"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
}

export function sendAudio(id, blob) {
  const form = new FormData();
  form.append("audio", blob, "speech.webm");
  return call(sessionUrl(id, "audio"), { method: "POST", body: form });
}

export function confirmStep(id) {
  return call(sessionUrl(id, "confirm"), { method: "POST" });
}

export function endSession(id) {
  // Best effort: the server also drops idle sessions by itself.
  return fetch(sessionUrl(id), { method: "DELETE", keepalive: true }).catch(() => {});
}

// ---------------------------------------------------------------- events -> the page

const SOURCE_NOTE = {
  rules: "",
  fallback: "the model did not answer, so this is the built-in advice",
};

/** One transcript line for an event, or null for events that are not shown as a line. */
export function lineFor(event) {
  const base = { seq: event.seq, text: event.text || "" };
  switch (event.kind) {
    case "user":
      return { ...base, who: "you", tone: "plain" };
    case "note":
      return { ...base, who: "jarvis", tone: /^Safety:/.test(base.text) ? "safety" : "quiet" };
    case "step":
      return { ...base, who: "jarvis", tone: "step" };
    case "finished":
      return { ...base, who: "jarvis", tone: "done" };
    case "warning":
      return { ...base, who: "jarvis", tone: "warn", note: event.detail || "" };
    case "advice": {
      const tone = event.trigger === "vision" ? "fix" : "plain";
      const note = event.source in SOURCE_NOTE ? SOURCE_NOTE[event.source] : `from ${event.source}`;
      return { ...base, who: "jarvis", tone, note };
    }
    default:
      return null; // "status": shown by the camera badge, not as a line
  }
}

/** What to read aloud for an event, or "" to stay quiet. */
export function spokenText(event) {
  if (["step", "advice", "finished", "warning"].includes(event.kind)) return event.text || "";
  if (event.kind === "note" && /^Safety:/.test(event.text || "")) return event.text;
  return "";
}

const VERDICTS = {
  correct: { text: "Step done", tone: "ok" },
  in_progress: { text: "Working on it, nothing wrong", tone: "idle" },
  incorrect: { text: "Something is off", tone: "bad" },
  uncertain: { text: "Could not tell from that view", tone: "idle" },
};

/** The camera badge: what the vision model last concluded. */
export function verdictLabel(state) {
  if (!state || !state.looks) return { text: "Jarvis has not looked yet", tone: "idle" };
  return VERDICTS[state.seen_status] || { text: "Looked", tone: "idle" };
}

export const emptyLive = { lines: [], state: null, lastSeq: 0 };

/** Fold a server answer ({events, state}) into what the panel shows. Events already shown are skipped. */
export function applyAnswer(live, answer) {
  const fresh = (answer.events || []).filter((e) => e.seq > live.lastSeq);
  const lines = fresh.map(lineFor).filter(Boolean);
  return {
    lines: lines.length ? [...live.lines, ...lines] : live.lines,
    state: answer.state || live.state,
    lastSeq: fresh.reduce((max, e) => Math.max(max, e.seq), live.lastSeq),
    fresh,
  };
}

export function progress(state) {
  if (!state) return { done: 0, total: 0, percent: 0 };
  const done = state.finished ? state.total : state.step - 1;
  return { done, total: state.total, percent: state.total ? Math.round((done / state.total) * 100) : 0 };
}

export function cameraError(err) {
  const name = err && err.name;
  if (name === "NotAllowedError") return "Camera access was blocked. Allow it in the browser's address bar, then turn the camera on again.";
  if (name === "NotFoundError") return "No camera was found. You can still type, and press “This step is done” yourself.";
  if (name === "NotReadableError") return "The camera is in use by another app. Close it there, then turn the camera on again.";
  return "The camera could not be started. You can still type, and press “This step is done” yourself.";
}
