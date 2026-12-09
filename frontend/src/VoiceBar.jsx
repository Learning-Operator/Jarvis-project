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
  const listeningRef=useRef(onListeningChange);listeningRef.current=onListeningChange;
  const enabledRef=useRef(enabled);enabledRef.current=enabled;
  const startRef=useRef(null);
  const reconnectTimer=useRef(null);
  const openingRef=useRef(false);
  const manualStop=useRef(false);
  const reconnectAttempts=useRef(0);
  const [interrupted,setInterrupted]=useState(false);
  const onSpeechStartRef=useRef(onSpeechStart);
  onSpeechStartRef.current=onSpeechStart;

  useEffect(() => () => {
    active.current = false;
    clearTimeout(reconnectTimer.current);
    queued.current = [];
    recorder.current?.stop();
    recorder.current = null;
    inFlight.current.forEach((controller) => controller.abort());
    listeningRef.current?.(false);
  }, []);

  useEffect(() => {
    if (autoStart && enabled && !active.current && !manualStop.current) void startTalking();
  }, [autoStart,enabled]);

  function stopMic() {
    manualStop.current=true;
    clearTimeout(reconnectTimer.current);reconnectAttempts.current=0;openingRef.current=false;
    setInterrupted(false);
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
    listeningRef.current?.(false);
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
        setStatus("Transcribing…");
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
                listeningRef.current?.(recording.current || foreground.current.size > 0);
                if (decision === "background") setStatus("Listening…");
                else setStatus(speaker.speaking ? "Considering your latest question…" : "Preparing a reply…");
              },
              onTranscript: (text) => { if (!controller.signal.aborted) { setHeard(text); setStatus("Preparing a reply…"); } },
              onReplyStart: () => { if (!controller.signal.aborted && !recording.current) { setPhase("replying"); setStatus("Preparing speech…"); } },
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
          if (active.current) listeningRef.current?.(recording.current || foreground.current.size > 0);
          if (request.current === controller) request.current = null;
          if (active.current && inFlight.current.size === 0) {
            listeningRef.current?.(recording.current);
            setPhase(recording.current ? "recording" : handsFree ? "listening" : "idle");
          }
          if (active.current && queued.current.length) void drain();
        }
    }
  }

  function ask(blob) {
    if (!active.current) return;
    reconnectAttempts.current=0;
    recording.current = false;
    // Bound unscreened room audio rather than letting old chatter build an unbounded backlog.
    queued.current = [{ blob, assistantSpeech:capturedSpeech.current }];
    void drain();
  }

  async function startTalking(recovering=false) {
    recovering=recovering===true;
    if(recovering && manualStop.current)return;
    if (!enabledRef.current || openingRef.current) return;
    openingRef.current=true;
    if(!recovering){reconnectAttempts.current=0;manualStop.current=false;}
    setInterrupted(false);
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
        onError:(message) => { active.current=false;openingRef.current=false;setStatus(message);setPhase("idle");listeningRef.current?.(false); },
        onConnectionChange:(state)=>{
          if(!active.current)return;
          const paused=state!=="running";setInterrupted(paused);
          if(paused)setStatus("Microphone interrupted · resuming…");
          else if(!recording.current && !request.current)setStatus("Listening…");
        },
        onDisconnected:(message)=>{
          if(!active.current)return;
          recording.current=false;active.current=false;
          queued.current=[];inFlight.current.forEach((controller)=>controller.abort());
          foreground.current.clear();
          recorder.current?.stop();recorder.current=null;listeningRef.current?.(false);
          openingRef.current=false;setInterrupted(true);
          if(reconnectAttempts.current<2 && enabledRef.current) {
            reconnectAttempts.current++;setStatus("Microphone disconnected · reconnecting…");setPhase("opening");
            reconnectTimer.current=setTimeout(()=>void startRef.current?.(true),400);
          } else {setPhase("idle");setStatus(`${message} Press Microphone on to reconnect.`);}
        },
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
          listeningRef.current?.(true);
          setPhase("recording");
          setStatus("Listening…");
        },
        onDiscard:() => {
          recording.current = false;
          listeningRef.current?.(recording.current || foreground.current.size > 0);
          setPhase(request.current ? "thinking" : handsFree ? "listening" : "idle");
          setStatus("Listening…");
        },
        onUtterance:ask,
      });
      recorder.current = mic;
      if (!(await mic.start()) || !active.current) {
        openingRef.current=false;active.current=false;
        mic.stop();
        if (recorder.current === mic) { recorder.current = null; setPhase("idle"); }
        else if (!active.current) setPhase("idle");
        return;
      }
    }
    openingRef.current=false;
    setStatus(handsFree ? "Listening. Speak to Jarvis." : "Listening…");
    if (handsFree) setPhase("listening");
    else recorder.current.begin();
  }

  startRef.current=startTalking;

  return (
    <div className="voicebar" role="group" aria-label="Voice">
      {phase === "idle" && <button type="button" disabled={!enabled} onClick={startTalking}>{handsFree ? "Microphone on" : "Start talking"}</button>}
      {phase === "recording" && !handsFree && <button type="button" onClick={() => recorder.current?.finish()}>Done talking</button>}
      {phase !== "idle" && <button type="button" onClick={stopMic}>Stop microphone</button>}
      {interrupted && phase!=="idle" && <button type="button" onClick={()=>recorder.current?.resume()?.catch(()=>setStatus("Press Stop microphone, then Microphone on to reconnect."))}>Resume microphone</button>}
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
      {heard && <span className="voice-heard">Heard: “{heard}”</span>}
      <span className="jarvis-activity" role="status" aria-live="polite" aria-busy={["opening","thinking","replying"].includes(phase)}>
        {["opening","thinking","replying"].includes(phase) && <i className="jarvis-spinner" aria-hidden="true" />}
        {status || (heard ? `“${heard}”` : "")}
      </span>
    </div>
  );
}
