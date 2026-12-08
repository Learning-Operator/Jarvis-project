import { useEffect, useRef, useState } from "react";
import "./vision.css";
import "./live.css";
import {
  applyAnswer, cameraError, confirmStep, emptyLive, endSession, fetchLiveStatus, progress, sendAudio, sendFrame,
  sendText, spokenText, startSession, verdictLabel,
} from "./live.js";
import CircuitView from "./CircuitView.jsx";

const FRAME_EVERY_MS = 250; // the server looks only when the table settles; 4 frames a second lets it notice that in ~0.75 s
const FRAME_WIDTH = 640;

function readAloud(text) {
  if (!text || typeof window === "undefined" || !window.speechSynthesis) return;
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

function stopTracks(stream) {
  if (stream) stream.getTracks().forEach((track) => track.stop());
}

// The live loop on the page: Jarvis follows the plan through the camera, says what to do next,
// points out mistakes, and answers what the user types or says.
export default function LivePanel({ plan }) {
  const [status, setStatus] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const [live, setLive] = useState(emptyLive);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraNote, setCameraNote] = useState("");
  const [speak, setSpeak] = useState(true);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(""); // "" | "look" | "say" | "audio" | "confirm"
  const [recording, setRecording] = useState(false);
  const [heardNote, setHeardNote] = useState("");

  const videoRef = useRef(null);
  const frameHeightRef = useRef(0); // height of the frames sent (their width is FRAME_WIDTH): correction boxes use it
  const [frameHeight, setFrameHeight] = useState(0);
  const canvasRef = useRef(null);
  const logRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const idRef = useRef(null);
  const liveRef = useRef(emptyLive);
  const speakRef = useRef(true);
  const inflightRef = useRef(false);
  const lookNowRef = useRef(false);

  useEffect(() => {
    fetchLiveStatus().then(setStatus);
  }, []);

  useEffect(() => {
    speakRef.current = speak;
    if (!speak && window.speechSynthesis) window.speechSynthesis.cancel();
  }, [speak]);

  // Leaving the page (or loading another plan) ends the session and releases camera and microphone.
  useEffect(() => () => {
    stopTracks(streamRef.current);
    if (recorderRef.current && recorderRef.current.state !== "inactive") recorderRef.current.stop();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    if (idRef.current) endSession(idRef.current);
  }, []);

  function stopCamera() {
    stopTracks(streamRef.current);
    streamRef.current = null;
    lookNowRef.current = false;
    setCameraOn(false);
    setBusy((b) => (b === "look" ? "" : b));
  }

  function absorb(answer) {
    const next = applyAnswer(liveRef.current, answer);
    liveRef.current = { lines: next.lines, state: next.state, lastSeq: next.lastSeq };
    setLive(liveRef.current);
    if (speakRef.current) next.fresh.forEach((event) => readAloud(spokenText(event)));
    if (next.state && next.state.finished) stopCamera(); // nothing left to watch
  }

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [live.lines]);

  // Attach the camera stream once the <video> element exists.
  useEffect(() => {
    const video = videoRef.current;
    if (cameraOn && video && streamRef.current && video.srcObject !== streamRef.current) {
      video.srcObject = streamRef.current;
      video.play().catch(() => {});
    }
  }, [cameraOn, sessionId]);

  const finished = Boolean(live.state && live.state.finished);

  // Send what the camera sees, one frame at a time, never two requests at once.
  useEffect(() => {
    if (!sessionId || !cameraOn || finished) return undefined;
    const timer = setInterval(() => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (inflightRef.current || !video || !canvas || video.readyState < 2 || !video.videoWidth) return;
      inflightRef.current = true;
      canvas.width = FRAME_WIDTH;
      canvas.height = Math.round((video.videoHeight / video.videoWidth) * FRAME_WIDTH);
      if (frameHeightRef.current !== canvas.height) {
        frameHeightRef.current = canvas.height;
        setFrameHeight(canvas.height);
      }
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      const lookNow = lookNowRef.current;
      lookNowRef.current = false;
      canvas.toBlob(async (blob) => {
        try {
          if (!blob || idRef.current !== sessionId) return;
          const answer = await sendFrame(sessionId, blob, lookNow);
          if (idRef.current === sessionId) absorb(answer);
        } catch (err) {
          if (idRef.current !== sessionId) return;
          if (err.status === 404) {
            expireSession();
            return;
          }
          setError(`${err.message} The camera is paused.`);
          stopCamera();
        } finally {
          inflightRef.current = false;
          if (lookNow) setBusy("");
        }
      }, "image/jpeg", 0.85);
    }, FRAME_EVERY_MS);
    return () => clearInterval(timer);
  }, [sessionId, cameraOn, finished]);

  async function startCamera() {
    setCameraNote("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraNote("This browser cannot use a camera here. You can still type, and press “This step is done” yourself.");
      return;
    }
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 } }, audio: false,
      });
      setCameraOn(true);
    } catch (err) {
      setCameraNote(cameraError(err));
    }
  }

  async function start() {
    setStarting(true);
    setError("");
    try {
      const answer = await startSession(plan);
      idRef.current = answer.id;
      setSessionId(answer.id);
      absorb(answer);
      await startCamera();
    } catch (err) {
      setError(err.message);
    } finally {
      setStarting(false);
    }
  }

  function end() {
    stopCamera();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    if (idRef.current) endSession(idRef.current);
    idRef.current = null;
    liveRef.current = emptyLive;
    setLive(emptyLive);
    setSessionId(null);
    setError("");
    setHeardNote("");
  }

  function expireSession() {
    end();
    setError("This live session ended. Start live guidance again.");
  }

  async function act(kind, request) {
    if (!sessionId || idRef.current !== sessionId) return null;
    setBusy(kind);
    setError("");
    try {
      const answer = await request();
      if (idRef.current !== sessionId) return null;
      absorb(answer);
      return answer;
    } catch (err) {
      if (idRef.current === sessionId) {
        if (err.status === 404) expireSession();
        else setError(err.message);
      }
      return null;
    } finally {
      setBusy("");
    }
  }

  async function submit(event) {
    event.preventDefault();
    const words = text.trim();
    if (!words || busy) return;
    setText("");
    setHeardNote("");
    await act("say", () => sendText(sessionId, words));
  }

  async function toggleRecording() {
    if (recording) {
      recorderRef.current.stop();
      return;
    }
    setHeardNote("");
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      setHeardNote("This browser cannot record here. Type your question instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      const chunks = [];
      recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      recorder.onstop = async () => {
        stopTracks(stream);
        setRecording(false);
        const answer = await act("audio", () => sendAudio(sessionId, new Blob(chunks, { type: recorder.mimeType })));
        if (answer && !answer.text) setHeardNote("I did not catch any words. Try again a little closer to the microphone.");
      };
      recorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch {
      setHeardNote("The microphone could not be used. Allow it in the browser, or type your question instead.");
    }
  }

  function lookNow() {
    lookNowRef.current = true;
    setBusy("look");
  }

  const state = live.state;
  const bar = progress(state);
  const current = state ? plan.steps[Math.min(state.step, plan.steps.length) - 1] : null;
  const verdict = verdictLabel(state);

  if (!sessionId) {
    const ready = status && status.ready;
    return (
      <div className="vp-shell lv-shell">
        <section className="lv-intro">
          <h2>Do it with Jarvis watching</h2>
          <p>
            Point your camera at your workspace. Jarvis reads out each step, checks your work when you take
            your hands away, tells you what to fix, and answers questions.
          </p>
          <p className={`tp-status ${status ? (ready ? "ok" : "off") : ""}`}>
            <span className="tp-light" />{status ? status.message : "Checking whether live guidance is available…"}
          </p>
          {error && <div className="vp-error" role="alert">{error}</div>}
          <button type="button" className="vp-go" onClick={start} disabled={!ready || starting}>
            {starting ? "Starting…" : "Start live guidance"}
          </button>
        </section>
      </div>
    );
  }

  return (
    <div className="vp-shell lv-shell">
      <div className="lv-work">
        <div className="lv-camera">
          <div className={`vp-frame lv-frame ${cameraOn ? "" : "off"}`}>
            <video ref={videoRef} muted playsInline aria-label="Your camera" />
            {cameraOn && <CorrectionBox correction={state.correction} frameHeight={frameHeight} />}
            {!cameraOn && <p className="lv-nocam">{finished ? "Camera off: the task is finished." : "Camera off"}</p>}
          </div>
          <canvas ref={canvasRef} hidden />
          <p className={`lv-verdict ${verdict.tone}`} role="status">
            <span className="tp-light" />{busy === "look" ? "Looking…" : verdict.text}
          </p>
          {state.seen && <p className="vp-caption">Jarvis saw: {state.seen}</p>}
          {cameraNote && <p className="vp-caption lv-note">{cameraNote}</p>}
          <div className="tp-row">
            {cameraOn
              ? <button type="button" className="vp-ghost" onClick={lookNow} disabled={Boolean(busy) || finished}>Look now</button>
              : <button type="button" className="vp-ghost" onClick={startCamera} disabled={finished}>Turn camera on</button>}
            {cameraOn && <button type="button" className="vp-ghost" onClick={stopCamera}>Turn camera off</button>}
          </div>
          <p className="vp-caption">
            Jarvis checks when your hands are out of view and the workspace is still.
          </p>
        </div>

        <div className="lv-side">
          <section>
            <h2>{finished ? "Finished" : `Step ${state.step} of ${state.total}`}</h2>
            <div className="vp-stepbar" role="progressbar" aria-label="Steps done" aria-valuemin={0}
                 aria-valuemax={bar.total} aria-valuenow={bar.done}>
              <i style={{ width: `${bar.percent}%` }} />
            </div>
            {!finished && current && (
              <>
                <p className="lv-instruction">{current.instruction}</p>
                <p className="tp-expect"><b>Camera should see</b> {current.expected_result}</p>
                {plan.meta?.circuit_view && (
                  <CircuitView view={plan.meta.circuit_view} step={state.step} title="This step on the board" />
                )}
              </>
            )}
            {!finished && (
              <button type="button" className="vp-ghost" onClick={() => act("confirm", () => confirmStep(sessionId))}
                      disabled={Boolean(busy)}>
                This step is done
              </button>
            )}
          </section>

          <section>
            <h3 className="vp-group">Conversation</h3>
            <ol className="lv-log" ref={logRef} role="log" aria-live="polite" aria-label="Conversation with Jarvis">
              {live.lines.map((line) => (
                <li key={line.seq} className={`lv-line ${line.who} ${line.tone}`}>
                  <span className="lv-who">{line.who === "you" ? "You" : "Jarvis"}</span>
                  <span className="lv-text">{line.text}{line.note && <small>{line.note}</small>}</span>
                </li>
              ))}
            </ol>
            {error && <div className="vp-error" role="alert">{error}</div>}
            <form className="lv-ask" onSubmit={submit}>
              <label htmlFor="lv-text" className="tp-label">Ask Jarvis</label>
              <div className="lv-askrow">
                <input id="lv-text" type="text" value={text} maxLength={500} autoComplete="off"
                       placeholder="For example: is this right?" onChange={(e) => setText(e.target.value)} />
                <button type="submit" className="vp-go" disabled={Boolean(busy) || !text.trim()}>
                  {busy === "say" ? "Sending…" : "Send"}
                </button>
              </div>
            </form>
            <div className="tp-row">
              <button type="button" className={`vp-ghost ${recording ? "lv-rec" : ""}`} onClick={toggleRecording}
                      disabled={busy !== "" && !recording} aria-pressed={recording}>
                {recording ? "Stop and send" : busy === "audio" ? "Transcribing…" : "Talk instead"}
              </button>
              <label className="lv-check">
                <input type="checkbox" checked={speak} onChange={(e) => setSpeak(e.target.checked)} />
                Read answers aloud
              </label>
              <button type="button" className="vp-ghost" onClick={end}>End session</button>
            </div>
            {heardNote && <p className="vp-caption lv-note">{heardNote}</p>}
          </section>
        </div>
      </div>
    </div>
  );
}


// Outline where Jarvis saw the mistake. The box is in the pixels of the frames sent to the server; the
// SVG uses the same coordinates and "slice", which crops exactly like the video's object-fit: cover.
function CorrectionBox({ correction, frameHeight }) {
  const box = correction && correction.box;
  if (!box || box.length !== 4 || !frameHeight) return null;
  const [x0, y0, x1, y1] = box;
  return (
    <svg className="lv-correction" viewBox={`0 0 ${FRAME_WIDTH} ${frameHeight}`} preserveAspectRatio="xMidYMid slice"
         aria-label={correction.say ? `Fix here: ${correction.say}` : "Fix here"} role="img">
      <rect x={x0} y={y0} width={Math.max(1, x1 - x0)} height={Math.max(1, y1 - y0)} rx="6" />
    </svg>
  );
}
