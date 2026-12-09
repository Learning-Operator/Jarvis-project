import { useEffect, useRef, useState } from "react";
import { Recorder } from "./voice/recorder.js";
import { speaker } from "./voice/speaker.js";

export default function VoiceBar({ context = "", onAudio, onListeningChange, onSpeechStart, autoStart = false, enabled = true }) {
  const [phase, setPhase] = useState("idle");
  const [status, setStatus] = useState("");
  const [heard, setHeard] = useState("");
  const [handsFree, setHandsFree] = useState(true);
  const [level, setLevel] = useState(0);
  const [rejection,setRejection]=useState(() => {
    try {const value=Number(localStorage.getItem("jarvis.audio-rejection"));return localStorage.getItem("jarvis.audio-rejection")!==null && Number.isFinite(value) ? Math.max(0,Math.min(100,value)) : 55;}
    catch {return 55;}
  });
  const rejectionRef=useRef(rejection);rejectionRef.current=rejection;
  const [gate,setGate]=useState({threshold:Math.pow(10,(-58+55*.30)/20),floor:.001,open:false});
  const [calibrating,setCalibrating]=useState(false);
  useEffect(() => {try {localStorage.setItem("jarvis.audio-rejection",String(rejection));} catch {}},[rejection]);
  const meter=(value) => Math.max(0,Math.min(100,(20*Math.log10(Math.max(.0001,value))+60)/45*100));
  const recorder = useRef(null);
  const active = useRef(false);
  const request = useRef(null);
  const sid = useRef(null);
  const queued = useRef([]);
  const inFlight = useRef(new Set());
  const foreground = useRef(new Set());
  const recording = useRef(false);
  const capturedSpeech = useRef("");
  const onAudioRef=useRef(onAudio);
  onAudioRef.current=onAudio;
  const onSpeechStartRef=useRef(onSpeechStart);
  onSpeechStartRef.current=onSpeechStart;

  useEffect(() => () => {
    active.current = false;
    queued.current = [];
    recorder.current?.stop();
    recorder.current = null;
    inFlight.current.forEach((controller) => controller.abort());
    onListeningChange?.(false);
  }, [onListeningChange]);

  useEffect(() => {
    if (autoStart && enabled && !active.current) void startTalking();
  }, [autoStart,enabled]);

  function stopMic() {
    active.current = false;
    recording.current = false;
    queued.current = [];
    recorder.current?.stop();
    recorder.current = null;
    inFlight.current.forEach((controller) => controller.abort());
    inFlight.current.clear();
    foreground.current.clear();
    request.current = null;
    speaker.bargeIn(); // this is an explicit button press, not incidental room speech
    onListeningChange?.(false);
    setPhase("idle");
    setCalibrating(false);
    setStatus("");
  }

  async function drain() {
    if (!active.current || !queued.current.length || inFlight.current.size >= 1) return;
    {
        const job = queued.current.pop();
        queued.current = [];
        const controller = new AbortController();
        inFlight.current.add(controller);
        request.current = controller;
        if (!recording.current) setPhase("thinking");
        setStatus("Checking whether that was for Jarvis…");
        try {
          let answer;
          if (onAudioRef.current) {
            answer = await onAudioRef.current(job.blob, controller.signal, {
              assistantSpeech: job.assistantSpeech,
              onRelevance: (decision) => {
                if (controller.signal.aborted || !active.current) return;
                if (decision !== "background") {
                  foreground.current.clear();
                  foreground.current.add(controller);
                  for (const other of inFlight.current) if (other !== controller) other.abort();
                }
                onListeningChange?.(recording.current || foreground.current.size > 0);
                if (decision === "background") setStatus("Listening…");
                else setStatus(speaker.speaking ? "Considering your latest question…" : "Preparing a reply…");
              },
              onTranscript: (text) => { if (!controller.signal.aborted) setHeard(text); },
              onReplyStart: () => { if (!controller.signal.aborted) setStatus(speaker.speaking ? "Replying…" : "Replying…"); },
            });
          } else {
            sid.current ||= crypto.randomUUID();
            const response = await fetch(`/api/audio/ask?sid=${sid.current}&context=${encodeURIComponent(context.slice(0,2000))}`,
              { method:"POST", headers:{"Content-Type":"audio/wav"}, body:job.blob, signal:controller.signal });
            answer = await response.json();
            if (!response.ok) throw new Error(answer.error || "Could not answer.");
            if (answer.reply && active.current) speaker.say(answer.reply);
          }
          if (!active.current || controller.signal.aborted) return;
          if (!answer?.ignored && answer?.text) setHeard(answer.text);
          setStatus("Listening…");
        } catch (error) {
          if (active.current && error.name !== "AbortError") setStatus(error.message || "Can't reach the server.");
        } finally {
          inFlight.current.delete(controller);
          foreground.current.delete(controller);
          if (active.current) onListeningChange?.(recording.current || foreground.current.size > 0);
          if (request.current === controller) request.current = null;
          if (active.current && inFlight.current.size === 0) {
            onListeningChange?.(recording.current);
            setPhase(recording.current ? "recording" : handsFree ? "listening" : "idle");
          }
          if (active.current && queued.current.length) void drain();
        }
    }
  }

  function ask(blob) {
    if (!active.current) return;
    recording.current = false;
    // Bound unscreened room audio rather than letting old chatter build an unbounded backlog.
    queued.current = [{ blob, assistantSpeech:capturedSpeech.current }];
    void drain();
  }

  async function startTalking() {
    if (!enabled || phase === "opening") return;
    setPhase("opening");
    setStatus("Opening microphone…");
    active.current = true;
    if (!recorder.current) {
      const mic = new Recorder({
        mode:handsFree ? "auto" : "manual", onLevel:setLevel,
        getThreshold:() => Math.pow(10,(-58+rejectionRef.current*.30)/20),
        onGateChange:setGate,
        onCalibrated:() => {setCalibrating(false);setStatus("Room noise measured. Listening for your voice…");},
        isSpeaking:() => speaker.speaking, canStart:() => active.current,
        onError:(message) => { setStatus(message); setPhase("idle"); onListeningChange?.(false); },
        onStart:() => {
          recording.current = true;
          capturedSpeech.current = (speaker.current?.text ||
            (speaker.lastSpoken && Date.now()-speaker.lastSpoken.at<1800 ? speaker.lastSpoken.text : "")).slice(0,1600);
          // Latest utterance owns the floor immediately; never let prior answers accumulate.
          speaker.bargeIn();
          queued.current=[];
          inFlight.current.forEach((controller) => controller.abort());
          foreground.current.clear();
          onSpeechStartRef.current?.();
          onListeningChange?.(true);
          setPhase("recording");
          setStatus("Listening…");
        },
        onDiscard:() => {
          recording.current = false;
          onListeningChange?.(recording.current || foreground.current.size > 0);
          setPhase(request.current ? "thinking" : handsFree ? "listening" : "idle");
          setStatus("Listening…");
        },
        onUtterance:ask,
      });
      recorder.current = mic;
      if (!(await mic.start()) || !active.current) {
        mic.stop();
        if (recorder.current === mic) { recorder.current = null; setPhase("idle"); }
        else if (!active.current) setPhase("idle");
        return;
      }
    }
    setStatus(handsFree ? "Listening. Jarvis filters background conversation." : "Listening…");
    if (handsFree) setPhase("listening");
    else recorder.current.begin();
  }

  return (
    <div className="voicebar" role="group" aria-label="Voice">
      {phase === "idle" && <button type="button" disabled={!enabled} onClick={startTalking}>{handsFree ? "Microphone on" : "Start talking"}</button>}
      {phase === "recording" && !handsFree && <button type="button" onClick={() => recorder.current?.finish()}>Done talking</button>}
      {phase !== "idle" && <button type="button" onClick={stopMic}>Stop microphone</button>}
      {phase !== "idle" && <span className={`voice-gate-meter ${gate.open ? "is-open" : ""}`} role="meter" aria-label="Microphone level and activation threshold" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(meter(level))}>
        <i style={{width:`${meter(level)}%`}} /><b style={{left:`${meter(gate.threshold)}%`}} />
      </span>}
      <label><input type="checkbox" checked={handsFree} onChange={(event) => { stopMic(); setHandsFree(event.target.checked); }} /> Auto-send</label>
      <label className="voice-threshold">Background rejection
        <input type="range" min="0" max="100" step="1" value={rejection} aria-label="Background speech rejection" title="Higher values require a louder nearby voice" onChange={(event) => setRejection(Number(event.target.value))} />
        <output>{rejection}%</output>
      </label>
      <button type="button" disabled={!active.current || phase==="recording" || calibrating} onClick={() => {
        if (recorder.current?.calibrateNoise()) {speaker.bargeIn();setCalibrating(true);setStatus("Measuring room noise · stay quiet for a moment…");}
      }}>{calibrating ? "Measuring…" : "Measure room noise"}</button>
      <span aria-live="polite">{status || (heard ? `“${heard}”` : "")}</span>
    </div>
  );
}
