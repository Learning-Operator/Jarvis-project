import { partName, placeText } from "./describe.js";

// Logic for the live guidance panel: talking to /api/loop and turning the loop's events into
// what the page shows and says. Plain JavaScript so it can be tested without a browser.

const readJson = (response) => response.json().catch(() => ({}));

async function call(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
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

export function startSession(plan, board = null, capture = null, startPaused = false, startStep = 1, quietMode = false) {
  return call("/api/loop/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ plan, quiet_mode:quietMode, start_step:startStep, start_paused:startPaused, ...(board ? { board } : {}), ...(capture ? { capture } : {}) }),
  });
}

export function sendFrame(id, blob, lookNow = false, interval = null) {
  const form = new FormData();
  form.append("frame", blob, "frame.jpg");
  if (interval !== null) form.append("interval_s", String(interval));
  if (lookNow) form.append("check", "1");
  return call(sessionUrl(id, "frame"), { method: "POST", body: form });
}

export function beginGuidance(id) {
  return call(sessionUrl(id, "start"), { method: "POST" });
}

export function previousStep(id, fromStep) {
  return call(sessionUrl(id,"navigate"), {method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({step_action:"back",from_step:fromStep})});
}

export function sendText(id, text) {
  return call(sessionUrl(id, "say"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
}

export function sendAudio(id, blob, signal) {
  const form = new FormData();
  form.append("audio", blob, "speech.wav");
  return call(sessionUrl(id, "audio"), { method: "POST", body: form, signal });
}

export function confirmStep(id,fromStep) {
  return call(sessionUrl(id, "confirm"), { method: "POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({from_step:fromStep}) });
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
    case "transition":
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
  if (event.source === "announced transition") return "";
  if (event.source === "vision unavailable") return "";
  if (event.kind==="step") return (event.text || "").replace(/^Step \d+ of \d+:\s*/i,"");
  if (["advice", "finished", "warning"].includes(event.kind)) return event.text || "";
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
    state: answer.state && (!live.state || answer.state.revision == null || live.state.revision == null
      || answer.state.revision >= live.state.revision) ? answer.state : live.state,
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

export function calibrateBoard(id, board) {
  return call(sessionUrl(id, "board"), {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ board }),
  });
}


export function stepFitNote(step) {
  try {
    const data = JSON.parse((step?.reference || "").split("\n")[0]);
    return data.connection_basis === "inferred" ? data.fit_check || "Check the inferred connection for fit." : "";
  } catch { return ""; }
}

export function planFromBuild(build) {
  let present = [];
  const inventory = new Map();
  for (const step of build.steps) for (const part of step.adds || []) {
    const name = partName(part);
    inventory.set(name, (inventory.get(name) || 0) + (part.attributes?.count || 1));
  }
  return {
    title: build.name, goal: build.meta?.incomplete_target || ["partial","needs_review"].includes(build.meta?.guide_status)
      ? `Work through the supported portion of ${build.name}. Unassigned parts remain; this is not the complete target.`
      : `Complete ${build.name}.`, needs_clarification: false,
    clarifying_questions: [], materials: [...inventory].map(([name, quantity]) => ({name, quantity: String(quantity), kind: "material"})), safety_notes: [], assumptions: [],
    meta: { ...(build.meta || {}), source: "build_walkthrough", build_id: build.build_id, reference_build: build },
    steps: build.steps.map((step, index) => {
      present = [...present, ...(step.adds || [])];
      const placements = (step.adds || []).map((part) => `${partName(part)}: ${placeText(part, build.domain)}`);
      return { index: index + 1, title: step.title || `Step ${index + 1}`, instruction: step.instruction,
        expected_result: step.expected_result || (build.domain === "anything" ? step.instruction : placements.join(". ") || step.instruction),
        common_mistakes: [], materials_used: (step.adds || []).map(partName),
        reference: `${step.reference || ""}\nBuild domain: ${build.domain}. Action type: ${step.action_type || "task"}. Parts listed below are identity context, not the completion condition.\n${JSON.stringify(present)}` };
    }),
  };
}


export function interruptConversation(id, turn, release = false) {
  return fetch(sessionUrl(id, "interrupt"), { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ turn, release }) }).catch(() => {});
}

export async function sendAudioStream(id, blob, signal, turn, onPacket, assistantSpeech = "", frame = null) {
  const form = new FormData();
  form.append("audio", blob, "speech.wav");
  form.append("turn", String(turn));
  form.append("assistant_speech",assistantSpeech.slice(0,1600));
  if (frame) form.append("frame", frame, "current-view.jpg");
  const response = await fetch(`${sessionUrl(id, "audio")}?stream=1`, { method: "POST", body: form, signal });
  if (!response.ok) {
    if (response.status === 409) throw new DOMException("Speech superseded","AbortError");
    const data = await readJson(response);
    const error = new Error(data.error || "Could not start the speech reply.");
    error.status = response.status;
    throw error;
  }
  if (!response.body) throw new Error("This browser could not open the speech stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", answer = null;
  function accept(line) {
    if (!line.trim()) return;
    const packet = JSON.parse(line);
    if (packet.type === "error") throw new Error(packet.error);
    if (packet.type === "interrupted") throw new DOMException("Speech interrupted", "AbortError");
    if (packet.type === "done") answer = packet.answer;
    else onPacket?.(packet);
  }
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) { buffer += decoder.decode(); break; }
      buffer += decoder.decode(value, { stream: true });
      let split;
      while ((split = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, split);
        buffer = buffer.slice(split + 1);
        accept(line);
      }
    }
    if (buffer.trim()) accept(buffer);
    if (!answer) throw new Error("The speech reply ended before it finished. Please try again.");
    return answer;
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}


export async function sendReferenceFrame(id, reference) {
  const blob = await fetch(reference.image).then((response) => response.blob());
  const form = new FormData();
  form.append("reference",blob,"expected-state.jpg");
  form.append("step",String(reference.step));
  return call(sessionUrl(id,"reference"),{ method:"POST",body:form });
}


export function advanceAfterSpeech(id,step) {
  return call(sessionUrl(id,"advance"),{ method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({step}) });
}


export function generateReferenceModel(id) {
  return call(sessionUrl(id,"reference-model"),{method:"POST"});
}


export function referenceModelStatus(id,signal) {
  return call(sessionUrl(id,"reference-model"),{signal});
}
export function setGuidancePace(id,action,reason="user") {
  return call(sessionUrl(id,"pace"),{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action,reason})});
}

export function fetchSessionState(id,after=0,signal) {
  return call(`${sessionUrl(id)}?after=${after}`,{signal});
}

export function prepareTransition(id,step) {
  return call(sessionUrl(id,"transition"),{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({step})});
}
