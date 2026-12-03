import { useEffect, useRef, useState } from "react";
import { Recorder } from "./voice/recorder.js";
import { speaker } from "./voice/speaker.js";

// context: short plain-text description of what Jarvis currently knows (step, parts, last check).
// phase: idle | recording | thinking. Press "Start talking", speak, press "Done talking".
export default function VoiceBar({ context = "" }) {
  const [phase, setPhase] = useState("idle");
  const [status, setStatus] = useState("");
  const [heard, setHeard] = useState("");
  const [handsFree, setHandsFree] = useState(false);
  const [level, setLevel] = useState(0);
  const rec = useRef(null), ctx = useRef(context), sid = useRef(Math.random().toString(36).slice(2));
  ctx.current = context;

  useEffect(() => () => rec.current?.stop(), []);
  useEffect(() => { rec.current?.stop(); rec.current = null; setPhase("idle"); }, [handsFree]);

  async function ask(blob) {
    setPhase("thinking"); setStatus("Thinking…");
    try {
      const r = await fetch(`/api/audio/ask?sid=${sid.current}&context=${encodeURIComponent(ctx.current.slice(0, 1500))}`,
        { method: "POST", headers: { "Content-Type": "audio/wav" }, body: blob });
      const j = await r.json();
      if (!r.ok) { setStatus(j.error || "Something went wrong."); return; }
      setHeard(j.text); setStatus(j.text ? "" : "Didn't catch that.");
      if (j.reply) speaker.say(j.reply);
    } catch { setStatus("Can't reach the server."); }
    finally { setPhase("idle"); }
  }

  async function ensureMic() {
    if (rec.current) return true;
    rec.current = new Recorder({
      mode: handsFree ? "auto" : "manual",
      onLevel: setLevel,
      isSpeaking: () => speaker.speaking,
      onError: (m) => { setStatus(m); setPhase("idle"); },
      onStart: () => { speaker.bargeIn(); setPhase("recording"); setStatus("Listening…"); },
      onUtterance: ask,
    });
    const ok = await rec.current.start();
    if (!ok) rec.current = null;
    return ok;
  }

  async function startTalking() {
    if (!(await ensureMic())) return;
    if (handsFree) { setStatus("Say something…"); setPhase("listening"); return; }
    rec.current.begin();
  }
  function doneTalking() { rec.current?.finish(); }
  function stopMic() { rec.current?.stop(); rec.current = null; speaker.bargeIn(); setPhase("idle"); setStatus(""); }

  const recording = phase === "recording";
  return (
    <div className="voicebar" role="group" aria-label="Voice">
      {phase === "idle" && <button type="button" onClick={startTalking}>{handsFree ? "Start listening" : "Start talking"}</button>}
      {phase === "listening" && <button type="button" onClick={stopMic}>Stop listening</button>}
      {recording && !handsFree && <button type="button" onClick={doneTalking}>Done talking</button>}
      {recording && handsFree && <button type="button" onClick={stopMic}>Stop listening</button>}
      {recording && <span className="voicelevel" style={{ width: 8 + Math.min(1, level * 8) * 40 }} />}
      <label style={{ fontSize: ".85em" }}>
        <input type="checkbox" checked={handsFree} onChange={(e) => setHandsFree(e.target.checked)} /> Hands-free
      </label>
      <span aria-live="polite">{status}{heard && !status ? `“${heard}”` : ""}</span>
    </div>
  );
}
