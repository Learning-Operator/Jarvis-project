// Logic for the task planner screen (box 1). Plain JavaScript so it can be tested without a browser.

export const MAX_PROMPT = 2000; // keep in step with MAX_PROMPT_CHARS in jarvis_instructions/generator.py
const JSON_HEADERS = { "Content-Type": "application/json" };

const readJson = (response) => response.json().catch(() => ({}));

export async function generatePlan(prompt, signal, context) {
  const response = await fetch("/api/instructions/generate", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(context ? { prompt, context } : { prompt }),
    signal,
  });
  const data = await readJson(response);
  if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
  return data;
}

export async function fetchStatus() {
  try {
    const response = await fetch("/api/instructions/status");
    return response.ok ? await readJson(response) : null;
  } catch {
    return null;
  }
}

export async function fetchExamples() {
  try {
    const response = await fetch("/api/instructions/examples");
    const data = response.ok ? await readJson(response) : [];
    return Array.isArray(data) ? data : [];
  } catch {
    return [];
  }
}

export async function fetchExample(id) {
  const response = await fetch(`/api/instructions/examples/${encodeURIComponent(id)}`);
  const data = await readJson(response);
  if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
  return data;
}

// After clarifying questions, send the original request plus the user's answers as one new request.
export function followUpPrompt(original, questions, answers) {
  const base = original.trim();
  const answer = answers.trim();
  const full = `\n\nMore detail from the user:\n${questions.map((q) => `Question: ${q}`).join("\n")}\nAnswer: ${answer}`;
  const short = `\n\nMore detail: ${answer}`;
  const extra = base.length + full.length <= MAX_PROMPT ? full : short;
  return (base.slice(0, Math.max(0, MAX_PROMPT - extra.length)) + extra).slice(0, MAX_PROMPT);
}

// Turn the /status reply into a one-line summary for the page.
export function statusLine(status) {
  if (!status) return { tone: "off", text: "Can't reach the Jarvis server. Is `python3 server.py` running?" };
  if (status.reachable === false) return { tone: "off", text: status.message || "The language model is not reachable." };
  if (status.model_installed === false) return { tone: "warn", text: status.message || "The model is not installed." };
  if (status.reachable === null) return { tone: "warn", text: `Model: ${status.model} (not checked)` };
  return { tone: "ok", text: `Model ready: ${status.model}` };
}

export function friendlyError(message) {
  if (/could not reach|not installed/i.test(message)) {
    return `${message} You can still load a saved example below.`;
  }
  return message;
}

export function formatElapsed(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}
