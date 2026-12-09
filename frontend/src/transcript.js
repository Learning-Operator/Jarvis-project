// Local transcript survives session restarts. Nothing is removed automatically.
export const TRANSCRIPT_KEY = "jarvis.transcript.v1";
export function readTranscript(storage) {
  try { const data = JSON.parse(storage.getItem(TRANSCRIPT_KEY) || "[]"); return Array.isArray(data) ? data : []; }
  catch { return []; }
}
export function appendTranscript(storage, entries) {
  const saved = readTranscript(storage), seen = new Set(saved.map((line) => line.id));
  for (const entry of entries) if (entry.text && !seen.has(entry.id)) { saved.push(entry); seen.add(entry.id); }
  storage.setItem(TRANSCRIPT_KEY, JSON.stringify(saved));
  return saved;
}
export function transcriptText(entries) {
  return entries.map((entry) => `${entry.task || "Jarvis"} · ${entry.at}\n${entry.who === "you" ? "You" : "Jarvis"}: ${entry.text}`).join("\n\n");
}
