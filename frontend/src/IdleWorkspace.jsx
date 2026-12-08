import { useEffect, useRef, useState } from "react";
import VoiceBar from "./VoiceBar.jsx";
import { speaker } from "./voice/speaker.js";
import { generatePlan, followUpPrompt } from "./planner.js";

// Silent voice-first workspace: permission/equipment setup does not start a task.
export default function IdleWorkspace({ onPlan, onPrompt }) {
  const video = useRef(null);
  const stream = useRef(null);
  const cameraGeneration = useRef(0);
  const awake = useRef(false);
  const originalTask = useRef("");
  const clarification = useRef(null);
  const planning = useRef(false);
  const [phase,setPhase] = useState("standby");
  const [cameraOn,setCameraOn] = useState(false);
  const [error,setError] = useState("");
  const [micAttempt,setMicAttempt] = useState(0);

  async function openCamera() {
    const generation = ++cameraGeneration.current;
    try {
      const next = await navigator.mediaDevices.getUserMedia({ video:{facingMode:"environment",width:{ideal:1280}},audio:false });
      if (cameraGeneration.current !== generation) { next.getTracks().forEach((track) => track.stop()); return; }
      stream.current?.getTracks().forEach((track) => track.stop());
      stream.current = next;
      if (video.current) { video.current.srcObject=next; video.current.play().catch(() => {}); }
      setCameraOn(true);
      setError("");
    } catch {
      if (cameraGeneration.current === generation) setError("Allow camera access to show your workspace. Guidance will still wait for your start phrase.");
    }
  }

  useEffect(() => {
    void openCamera();
    return () => {
      cameraGeneration.current++;
      stream.current?.getTracks().forEach((track) => track.stop());
      speaker.bargeIn();
    };
  }, []);

  async function audioInput(blob,signal) {
    if (planning.current) return {ignored:true,text:""};
    const endpoint = awake.current ? "task-input" : "start-command";
    const context = clarification.current?.clarifying_questions?.join(" ") || "";
    const response = await fetch(`/api/audio/${endpoint}?context=${encodeURIComponent(context.slice(0,800))}`,
      {method:"POST",headers:{"Content-Type":"audio/wav"},body:blob,signal});
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.error || "Could not hear that.");
    if (signal.aborted) return {ignored:true,text:""};
    if (!awake.current) {
      if (answer.start) {
        awake.current = true;
        setPhase("listening");
        speaker.say("I'm here. Tell me what you'd like to work on.");
      }
      return answer;
    }
    if (!answer.text) return {ignored:true,text:""};
    planning.current = true;
    setPhase("planning");
    try {
      let request = answer.text;
      if (clarification.current) request = followUpPrompt(originalTask.current,clarification.current.clarifying_questions,answer.text);
      else originalTask.current = request;
      onPrompt?.(originalTask.current);
      const plan = await generatePlan(request,signal);
      if (signal.aborted) return {ignored:true,text:""};
      clarification.current = plan.needs_clarification ? plan : null;
      if (plan.needs_clarification) {
        setPhase("listening");
        speaker.say(plan.clarifying_questions.join(" "));
      }
      onPlan(plan);
      return answer;
    } catch (err) {
      if (err.name !== "AbortError") { setError(err.message); setPhase("listening"); }
      throw err;
    } finally {
      planning.current = false;
    }
  }

  return <div className="vp-shell lv-shell">
    <header className="lv-session-heading"><div><p className="workspace-eyebrow">STANDBY</p><h2>Ready when you are.</h2></div></header>
    <div className="lv-work">
      <div className="lv-camera">
        <div className={`vp-frame lv-frame ${cameraOn ? "" : "off"}`}>
          <video ref={video} muted playsInline aria-label="Your camera" />
          <div className="lv-prompter"><div className="lv-prompter-copy">
            <span className="lv-prompter-step">{phase === "standby" ? "WAITING FOR YOUR VOICE" : phase === "planning" ? "PREPARING YOUR PROJECT" : "LISTENING"}</span>
            <p className="lv-prompter-instruction">{phase === "standby" ? "OK Jarvis, let’s start." : phase === "planning" ? "Building your plan and reference geometry…" : "Tell Jarvis what you’d like to work on."}</p>
          </div></div>
          <div className="lv-mini-reference" aria-label="3D task reference"><span>3D reference</span>
            <div className="lv-reference-empty"><p>Your task’s geometry will appear here once a project is ready.</p></div>
          </div>
        </div>
        {!cameraOn && <button type="button" className="vp-ghost" onClick={() => {void openCamera();setMicAttempt((value) => value+1);}}>Enable camera & microphone</button>}
      </div>
      <div className="lv-side"><section>
        <h2>{phase === "standby" ? "Standby" : "Voice workspace"}</h2>
        <p className="tp-expect">Camera and microphone readiness do not start guidance.</p>
        <VoiceBar key={micAttempt} autoStart onAudio={audioInput} />
        {error && <p className="vp-error" role="alert">{error}</p>}
      </section></div>
    </div>
  </div>;
}
