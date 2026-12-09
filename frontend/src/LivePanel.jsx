import { useCallback, useEffect, useRef, useState } from "react";
import "./vision.css";
import "./live.css";
import {
  applyAnswer, cameraError, confirmStep, fetchSessionState, emptyLive, endSession, fetchLiveStatus, progress, sendFrame,
  stepFitNote, previousStep, beginGuidance, sendText, sendAudioStream, sendReferenceFrame, advanceAfterSpeech, prepareTransition, generateReferenceModel, referenceModelStatus, setGuidancePace, interruptConversation, spokenText, startSession, verdictLabel,
} from "./live.js";
import { captureSize, focusCameraTrack } from "./camera-frame.js";
import CircuitView from "./CircuitView.jsx";
import Viewer from "./Viewer.jsx";
import VoiceBar from "./VoiceBar.jsx";
import { wantsDetail } from "./voice/requests.js";
import BoardCalibration from "./BoardCalibration.jsx";
import { speaker, prefetchSpeech, discardPreparedSpeech } from "./voice/speaker.js";
import { calibrateBoard } from "./live.js";
import { readTranscript, appendTranscript, transcriptText } from "./transcript.js";
import { stepReview, stepAnnouncement, referenceData } from "./guide-review.js";

const FRAME_EVERY_MS = 250; // the server looks only when the table settles; this is just the sampling rate
const FRAME_MAX_EDGE = 1920;

function stopTracks(stream) {
  if (stream) stream.getTracks().forEach((track) => track.stop());
}

// The live loop on the page: Jarvis follows the plan through the camera, says what to do next,
// points out mistakes, and answers what the user types or says.
export default function LivePanel({ plan: initialPlan, build: initialBuild, visible = true, onPlanRevision }) {
  const [plan, setActivePlan] = useState(initialPlan);
  const appliedPlanRevision = useRef(initialPlan.meta?.live_plan_revision || 0);
  const build = plan.meta?.live_plan_revision ? undefined : initialBuild;
  const obsoletePhotoGuide = plan.meta?.source === "build_walkthrough"
    && plan.meta?.reference_build?.build_id === "photo_original_guide" && !plan.meta?.visual_context?.length;
  const [status, setStatus] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const [live, setLive] = useState(emptyLive);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraNote, setCameraNote] = useState("");
  const [speechNote, setSpeechNote] = useState("");
  const [framesSent, setFramesSent] = useState(0);
  const [checkInterval, setCheckInterval] = useState(3);
  const [showOverlay, setShowOverlay] = useState(true);
  const [speak, setSpeak] = useState(true);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(""); // "" | "look" | "say" | "audio" | "confirm"
  const [calibration, setCalibration] = useState(null);
  const [generatedReference,setGeneratedReference] = useState(null);
  const [stepAnimations,setStepAnimations]=useState({});
  const [referenceLoading,setReferenceLoading] = useState(false);
  const [referenceError,setReferenceError] = useState("");
  const [autoAdvance,setAutoAdvance] = useState(true);
  const autoAdvanceRef=useRef(true);
  const referenceAbort=useRef(null);
  const away=useRef(false);
  const workspacePause=useRef(Promise.resolve());
  const referenceAttempt = useRef(null);
  const animationBatchSession=useRef(null);

  const videoRef = useRef(null);
  const frameSizeRef = useRef({width:0,height:0});
  const [frameSize,setFrameSize] = useState({width:0,height:0});
  const canvasRef = useRef(null);
  const logRef = useRef(null);
  const streamRef = useRef(null);
  const voiceActiveRef = useRef(false);
  const hintStepRef = useRef(null);
  const [savedTranscript, setSavedTranscript] = useState(() => readTranscript(localStorage));
  const [transcriptNote, setTranscriptNote] = useState("");
  const hintSpokenAtRef=useRef(0);
  const pendingStartRef = useRef(null);
  const announcedStartRef = useRef(null);
  const deferredCorrectionRef = useRef(null);
  const interruptBarrierRef=useRef(Promise.resolve());
  const autoSpeechAfter=useRef(0);
  const conversationTurnRef = useRef(0);
  const acceptedTurnRef = useRef(0);
  const quietModeRef = useRef(false);
  const transitionKeyRef = useRef(null);
  const transitionBlockedRef = useRef(null);
  const calibrationRef = useRef(false);
  const voiceActivity = useCallback((active) => {
    voiceActiveRef.current=active;
    if (!active) {
      autoSpeechAfter.current=Date.now()+1500;
      if (idRef.current) void interruptConversation(idRef.current,conversationTurnRef.current,true);
    }
  },[]);
  const beginUserSpeech=useCallback(() => {
    voiceActiveRef.current=true;
    autoSpeechAfter.current=Infinity;
    speaker.bargeIn();
    discardPreparedSpeech();
    deferredCorrectionRef.current=null;
    transitionKeyRef.current=null;
    transitionBlockedRef.current=null;
    const turn=++conversationTurnRef.current;
    acceptedTurnRef.current=turn;
    if (idRef.current) interruptBarrierRef.current=interruptConversation(idRef.current,turn);
  },[]);
  const idRef = useRef(null);
  const liveRef = useRef(emptyLive);
  const speakRef = useRef(true);
  const inflightRef = useRef(false);
  const cameraGeneration = useRef(0);
  const preparedOnce = useRef(false);
  const recovering=useRef(false);

  useEffect(() => {
    const error = (event) => setSpeechNote(event.detail);
    window.addEventListener("jarvis-speech-error", error);
    return () => window.removeEventListener("jarvis-speech-error", error);
  }, []);

  useEffect(() => {
    let cancelled=false;
    const refresh=() => fetchLiveStatus().then((value) => {if (!cancelled) setStatus(value);});
    void refresh();
    const timer=status?.ready ? null : setInterval(refresh,1500);
    return () => {cancelled=true;if (timer) clearInterval(timer);};
  }, [status?.ready]);

  useEffect(() => {
    if (visible && status?.ready && !obsoletePhotoGuide && !preparedOnce.current) {
      preparedOnce.current = true;
      void start();
    }
  }, [status?.ready,visible,obsoletePhotoGuide]);

  useEffect(() => {
    if (!visible || !sessionId || !live.state?.guidance_started || animationBatchSession.current===sessionId) return;
    animationBatchSession.current=sessionId;
    generateReferenceModel(sessionId).then((answer) => {
      if (idRef.current!==sessionId) return;
      if (answer.reference_builds) setStepAnimations((models) => ({...models,...answer.reference_builds}));
    }).catch((err) => {if (idRef.current===sessionId) setReferenceError(err.message);});
  },[visible,sessionId,live.state?.guidance_started]);

  useEffect(() => {
    const step=live.state?.step || 1;
    const available=(build && !["anything","objects3d"].includes(build.domain)) || plan.meta?.circuit_view
      || (plan.meta?.reference_build && plan.meta.reference_build.domain!=="objects3d" && !plan.meta.reference_build.reference_step);
    const attempt=`${sessionId}:${step}`;
    if (visible && sessionId && live.state?.guidance_started && !available && !referenceLoading
        && !stepAnimations[step] && generatedReference?.reference_step!==step && referenceAttempt.current!==attempt) {
      referenceAttempt.current=attempt;
      void loadReference();
    }
  },[sessionId,visible,plan,build,generatedReference,referenceLoading,stepAnimations,live.state?.step,live.state?.guidance_started]);

  useEffect(() => {
    if (!sessionId || !live.state?.guidance_started) return;
    const controller=new AbortController();
    referenceModelStatus(sessionId,controller.signal).then((answer) => {
      if (idRef.current!==sessionId || controller.signal.aborted) return;
      if (answer.reference_builds) setStepAnimations((models) => ({...models,...answer.reference_builds}));
    }).catch(() => {});
    return () => controller.abort();
  },[sessionId,live.state?.guidance_started,live.state?.animations_ready]);

  async function loadReference() {
    const id=idRef.current;
    if (!id || referenceLoading || !liveRef.current.state?.guidance_started) return;
    const controller=new AbortController();referenceAbort.current=controller;
    setReferenceLoading(true);setReferenceError("");
    try {
      let answer=await generateReferenceModel(id);
      const deadline=Date.now()+100000;
      while ((answer.status==="building" || answer.pending) && idRef.current===id && !controller.signal.aborted) {
        if (Date.now()>deadline) throw new Error("3D generation is still running. Your project is safe; retry the preview shortly.");
        await new Promise((resolve) => setTimeout(resolve,1500));
        if (controller.signal.aborted) return;
        answer=await referenceModelStatus(id,controller.signal);
      }
      if (idRef.current!==id || controller.signal.aborted) return;
      if (answer.status==="error") throw new Error(answer.error);
      if (answer.reference_builds) setStepAnimations((models) => ({...models,...answer.reference_builds}));
      if (answer.reference_build) {
        setGeneratedReference(answer.reference_build);
        setStepAnimations((models) => ({...models,[answer.reference_build.reference_step]:answer.reference_build}));
      }
      if (answer.state) absorb(answer);
    } catch (err) {
      if (err.name!=="AbortError" && idRef.current===id) setReferenceError(err.message);
    } finally {
      if (idRef.current===id) setReferenceLoading(false);
    }
  }

  useEffect(() => {
    autoAdvanceRef.current=autoAdvance;
    if (autoAdvance) announceTransition(liveRef.current.state);
  },[autoAdvance]);

  useEffect(() => {
    if (!visible) {
      away.current=true;
      stopCamera();speaker.bargeIn();
      if (idRef.current && liveRef.current.state?.guidance_started && !liveRef.current.state?.paused) {
        const id=idRef.current;
        workspacePause.current=setGuidancePace(id,"pause","workspace").then((answer) => {
          if (idRef.current===id) absorb(answer);
          return answer;
        }).catch(() => null);
      }
    } else if (away.current && idRef.current) {
      away.current=false;
      const id=idRef.current;
      void workspacePause.current.then(async () => {
        if (idRef.current!==id) return;
        if (liveRef.current.state?.pause_reason==="workspace") absorb(await setGuidancePace(id,"resume"));
        await startCamera();
      }).catch((err) => setError(err.message));
    }
  },[visible]);

  useEffect(() => {
    speakRef.current = speak;
    if (!speak) speaker.bargeIn();
  }, [speak]);

  // Leaving the page (or loading another plan) ends the session and releases camera and microphone.
  useEffect(() => () => {
    stopTracks(streamRef.current);
    referenceAbort.current?.abort();
    speaker.bargeIn();
    if (idRef.current) endSession(idRef.current);
  }, []);

  function stopCamera() {
    cameraGeneration.current += 1;
    stopTracks(streamRef.current);
    streamRef.current = null;
    setCameraOn(false);
    setBusy((b) => (b === "look" ? "" : b));
  }

  function speakCommittedNavigation(answer,group,alreadySpoken=false) {
    const nav=answer.navigation;
    if (!nav?.applied) return;
    const hasReply=speaker.current?.group===group || speaker.items.some((item) => item.group===group);
    if (!hasReply && !alreadySpoken && speakRef.current && !quietModeRef.current && nav.instruction)
      speaker.say(nav.instruction,{ttlMs:12000,key:`committed-nav-${nav.from_step}-${nav.to_step}`});
    if (!cameraOn && visible && !answer.state?.finished) void startCamera();
  }

  async function announceTransition(state,force = false) {
    if (!state?.completion?.pending || !idRef.current || state.paused) return;
    const id=idRef.current,key=`${id}:${state.step}`;
    if (!force && (Date.now()<autoSpeechAfter.current || (!autoAdvanceRef.current && !state.advance_requested)
        || voiceActiveRef.current || transitionKeyRef.current===key
        || transitionBlockedRef.current===key)) return;
    const userTurn=conversationTurnRef.current;
    transitionKeyRef.current=key;
    try {
      if (idRef.current!==id || userTurn!==conversationTurnRef.current) return;
      const committed=await advanceAfterSpeech(id,state.step);
      if (idRef.current!==id) return;
      const moved=committed.state?.step!==state.step || committed.state?.finished;
      if (!moved) transitionKeyRef.current = null;
      absorb(committed);
      if (moved && userTurn===conversationTurnRef.current && speakRef.current && !quietModeRef.current) {
        const nextStep = plan.steps[(committed.state?.step || 1) - 1];
        pendingStartRef.current = { id, step:committed.state.step, finished:committed.state.finished,
          text:committed.state.finished ? ((plan.meta?.incomplete_target || ["partial","needs_review"].includes(plan.meta?.guide_status))
            ? "You’ve reached the end of this guide." : "Task complete. Nice work.") : (nextStep ? stepAnnouncement(nextStep) : state.completion.speech) };

      }
    } catch(err) {
      transitionKeyRef.current=null;transitionBlockedRef.current=null;
      if (err.status===404) void expireSession();else setError(err.message);
    }
  }

  function absorb(answer, { conversationSpoken = false } = {}) {
    if (answer.state?.plan && answer.state.plan_revision > appliedPlanRevision.current) {
      appliedPlanRevision.current = answer.state.plan_revision;
      setActivePlan(answer.state.plan);
      onPlanRevision?.(answer.state.plan);
      discardPreparedSpeech();
      pendingStartRef.current = null;
      transitionKeyRef.current = transitionBlockedRef.current = null;
      referenceAbort.current?.abort();
      setReferenceLoading(false);
      referenceAttempt.current = null;
      animationBatchSession.current = null;
      setGeneratedReference(null); setStepAnimations({}); setReferenceError("");
    }
    const justStarted = !liveRef.current.state?.guidance_started && answer.state?.guidance_started;
    if (justStarted) {
      const step = plan.steps[(answer.state.step || 1) - 1];
      pendingStartRef.current = { id: idRef.current, step: answer.state.step || 1,
        text: step ? stepAnnouncement(step) : "" };
    }
    const next = applyAnswer(liveRef.current, answer);
    liveRef.current = { lines: next.lines, state: next.state, lastSeq: next.lastSeq };
    setLive(liveRef.current);
    if (next.fresh.length) {
      const sequences = new Set(next.fresh.map((event) => event.seq));
      const entries = next.lines.filter((line) => sequences.has(line.seq) && line.tone !== "quiet")
        .map((line) => ({ ...line, id: `${idRef.current}:${line.seq}`, task: plan.title, at: new Date().toISOString() }));
      try { setSavedTranscript(appendTranscript(localStorage, entries)); }
      catch {
        setSavedTranscript((previous) => {
          const known = new Set(previous.map((line) => line.id));
          return [...previous, ...entries.filter((line) => !known.has(line.id))];
        });
        setTranscriptNote("Transcript storage is full. Download your transcript to keep a copy.");
      }
    }
    quietModeRef.current=Boolean(next.state?.quiet_mode);
    if (!next.state?.completion?.pending) {
      transitionKeyRef.current = transitionBlockedRef.current = null;
    }
    if (next.state?.seen_status !== "incorrect") deferredCorrectionRef.current = null;
    if (speakRef.current && !next.state?.paused && !voiceActiveRef.current) next.fresh.forEach((event) => {
      if (event.client_turn!=null && event.client_turn<conversationTurnRef.current) return;
      const direct=event.source==="conversation" && answer.allow_reply===true;
      if (quietModeRef.current && !direct) return;
      if (event.source!=="conversation" && (Date.now()<autoSpeechAfter.current || speaker.speaking)) return;
      // Streamed answers have their own playback. Event polling is a transcript, never a second voice queue.
      if (event.source === "conversation") return;
      if (justStarted && event.kind === "step") return; // durable startup playback handles this once
      const text = spokenText(event);
      if (!text) return;
      if (event.kind === "step" || event.kind === "finished") speaker.bargeIn();
      const correction = event.kind === "advice" && event.trigger === "vision";
      if (correction) speaker.bargeIn();
      if (event.source === "conversation") {
        const group = `event-${event.seq}`;
        discardPreparedSpeech();
        speaker.supersede("conversation",group);
        speaker.say(text,{ttlMs:10000,channel:"conversation",group});
      } else speaker.say(text, correction ? { priority: 1, ttlMs: 1500, key: "correction" } : { ttlMs: 15000 });
    });
    announceTransition(next.state);
    if (next.state && next.state.finished) stopCamera(); // nothing left to watch
  }

  // A wake phrase ends inside the speech cooldown. Keep its first instruction until it can play.
  useEffect(() => {
    const timer = setInterval(() => {
      const pending = pendingStartRef.current;
      if (!pending || !visible) return;
      const state = liveRef.current.state;
      if (pending.id !== idRef.current || state?.step !== pending.step || state?.quiet_mode) {
        pendingStartRef.current = null;
        return;
      }
      const key = `${pending.id}:${pending.step}:${pending.finished ? "finished" : "step"}`;
      if (announcedStartRef.current === key) { pendingStartRef.current = null; return; }
      if (!speakRef.current || state?.paused || voiceActiveRef.current || speaker.speaking
          || Date.now() < autoSpeechAfter.current) return;
      if (pending.text) {
        announcedStartRef.current = key;
        pendingStartRef.current = null;
        speaker.say(pending.text, { ttlMs: 15000, key: `start-${key}` });
      }
    }, 100);
    return () => clearInterval(timer);
  }, [visible]);

  // Progress is server state, not dependent on a successful image upload or an audio response.
  useEffect(() => {
    if (!visible || !sessionId) return;
    const controller=new AbortController();let busy=false;
    const poll=async () => {
      if (busy || idRef.current!==sessionId) return;
      busy=true;
      try {
        const answer=await fetchSessionState(sessionId,liveRef.current.lastSeq,controller.signal);
        if (!controller.signal.aborted && idRef.current===sessionId) absorb(answer);
      } catch(err) {
        if (err.status===404 && idRef.current===sessionId) void expireSession();
      } finally {busy=false;}
    };
    const timer=setInterval(poll,1000);
    return () => {clearInterval(timer);controller.abort();};
  },[sessionId,visible]);

  // Retry when speech finishes even if the camera has no new frame to deliver.
  useEffect(() => {
    if (!visible || !sessionId || !live.state?.completion?.pending) return;
    const timer=setInterval(() => announceTransition(liveRef.current.state),300);
    return () => clearInterval(timer);
  },[visible,sessionId,live.state?.completion?.pending]);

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
      if (calibrationRef.current || inflightRef.current || !video || !canvas || video.readyState < 2 || !video.videoWidth) return;
      inflightRef.current = true;
      const size=captureSize(video.videoWidth,video.videoHeight,FRAME_MAX_EDGE);
      canvas.width=size.width;canvas.height=size.height;
      if (frameSizeRef.current.width!==size.width || frameSizeRef.current.height!==size.height) {
        frameSizeRef.current=size;setFrameSize(size);
      }
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(async (blob) => {
        try {
          if (!blob || idRef.current !== sessionId) return;
          const answer = await sendFrame(sessionId, blob, false, checkInterval);
          if (idRef.current === sessionId) {
            setFramesSent((count) => count + 1);
            absorb(answer);
          }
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
        }
      }, "image/jpeg", 0.94);
    }, FRAME_EVERY_MS);
    return () => clearInterval(timer);
  }, [sessionId, cameraOn, finished, checkInterval]);

  async function startCamera() {
    setCameraNote("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraNote("This browser cannot use a camera here. You can still type, and press “This step is done” yourself.");
      return;
    }
    const requestedSession = idRef.current;
    const generation = ++cameraGeneration.current;
    let timeout;
    try {
      const requestedStream = navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 24, max: 30 } }, audio: false,
      }).then((stream) => {
        if (generation !== cameraGeneration.current || idRef.current !== requestedSession) {
          stopTracks(stream);
          throw new Error("Camera request cancelled.");
        }
        return stream;
      });
      const stream = await Promise.race([requestedStream, new Promise((_, reject) => {
        timeout = setTimeout(() => {
          if (generation === cameraGeneration.current) cameraGeneration.current += 1;
          reject(new Error("Camera permission did not respond. Open http://127.0.0.1:5173 in Chrome or Safari and allow the camera."));
        }, 12000);
      })]);
      if (idRef.current !== requestedSession || generation !== cameraGeneration.current) { stopTracks(stream); return; }
      streamRef.current = stream;
      void focusCameraTrack(stream.getVideoTracks()[0]);
      setCameraOn(true);
    } catch (err) {
      if (idRef.current === requestedSession) setCameraNote(err.name === "Error" ? err.message : cameraError(err));
    } finally {
      clearTimeout(timeout);
    }
  }

  async function start() {
    if (obsoletePhotoGuide) { setError("This old photo guide has no original visual references. Regenerate it from Project; its previous attachment instructions are not reliable."); return; }
    setStarting(true);
    setError("");
    speaker.bargeIn();
    setFramesSent(0);
    try {
      const answer = await startSession(plan, null, { interval_s: checkInterval }, true);
      idRef.current = answer.id;
      setSessionId(answer.id);
      setStarting(false);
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
    referenceAbort.current?.abort();
    speaker.bargeIn();
    if (idRef.current) endSession(idRef.current);
    idRef.current = null;
    liveRef.current = emptyLive;
    setLive(emptyLive);
    setSessionId(null);
    setError("");
    closeCalibration();
  }

  async function expireSession() {
    if (obsoletePhotoGuide) {
      end();
      setError("The old photo guide cannot resume without its original visual references. Regenerate it from Project.");
      return;
    }
    if (recovering.current) return;
    recovering.current=true;
    const previous=liveRef.current.state;
    const step=previous?.step || 1;
    const started=Boolean(previous?.guidance_started);
    end();
    setStarting(true);
    try {
      const answer=await startSession(plan,null,{interval_s:checkInterval},!started,step,Boolean(previous?.quiet_mode));
      liveRef.current=emptyLive;
      idRef.current=answer.id;setSessionId(answer.id);
      referenceAttempt.current=null;setGeneratedReference(null);setStepAnimations({});setReferenceLoading(false);
      transitionKeyRef.current=null;transitionBlockedRef.current=null;
      if (previous?.paused) {
        const paused=await setGuidancePace(answer.id,"pause");
        absorb(paused);
      } else absorb(answer);
      setSpeechNote("Reconnected · your current step is restored.");
      await startCamera();
    } catch(err) {setError(`Could not reconnect: ${err.message}`);}
    finally {setStarting(false);recovering.current=false;}
  }

  async function act(kind, request) {
    if (!sessionId || idRef.current !== sessionId) return null;
    setBusy(kind);
    const requestTurn=conversationTurnRef.current;
    setError("");
    try {
      const answer = await request();
      if (idRef.current !== sessionId) return null;
      if (kind==="say" && requestTurn!==conversationTurnRef.current) return null;
      absorb(answer);
      if (kind==="say" && requestTurn===conversationTurnRef.current && answer.allow_reply && speakRef.current) {
        const reply=(answer.events || []).filter((event) => event.source==="conversation").map((event) => event.text).join(" ");
        if (reply) {
          speaker.supersede("conversation",`typed-${requestTurn}`);
          speaker.say(reply,{ttlMs:12000,channel:"conversation",group:`typed-${requestTurn}`});
        }
      }
      speakCommittedNavigation(answer,`typed-${requestTurn}`);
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

  async function currentViewBlob() {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth) return null;
    // Separate canvas: the periodic capture loop must not overwrite this turn's photo.
    const canvas = document.createElement("canvas");
    const size=captureSize(video.videoWidth,video.videoHeight,FRAME_MAX_EDGE);
    canvas.width=size.width;canvas.height=size.height;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.94));
  }

  async function submit(event) {
    event.preventDefault();
    const words = text.trim();
    if (!words || busy) return;
    setText("");
    beginUserSpeech();
    await interruptBarrierRef.current;
    voiceActiveRef.current=false;
    autoSpeechAfter.current=Date.now()+1500;
    const view = await currentViewBlob();
    await act("say", async () => {
      if (view && sessionId === idRef.current) await sendFrame(sessionId, view, false, checkInterval);
      return sendText(sessionId, words);
    });
  }

  async function askAudio(blob, signal, callbacks = {}) {
    const turn = ++conversationTurnRef.current;
    const group = `voice-${turn}`;
    const wasStarted = Boolean(liveRef.current.state?.guidance_started);
    let accepted = false, detailed = false, spokenCount = 0, spokenChars = 0, spokenSentences = 0;
    await interruptBarrierRef.current;
    if (signal?.aborted || turn!==conversationTurnRef.current) return null;
    const view = await currentViewBlob();
    if (signal?.aborted || turn !== conversationTurnRef.current) return null;
    const answer = await sendAudioStream(sessionId, blob, signal, turn, (packet) => {
      if (signal?.aborted || idRef.current !== sessionId || turn!==conversationTurnRef.current) return;
      if (packet.type === "relevance") {
        if (packet.decision !== "background") {
          if (turn < acceptedTurnRef.current) return;
          acceptedTurnRef.current = turn;
          accepted = true;
          discardPreparedSpeech();
          speaker.bargeIn();
          speaker.supersede("conversation",group);
        }
        callbacks.onRelevance?.(packet.decision);
      }
      if (accepted && turn !== acceptedTurnRef.current) return;
      if (packet.type === "control") {
        quietModeRef.current=packet.action === "quiet";
        if (quietModeRef.current) {
          speaker.bargeIn();
          discardPreparedSpeech();
          setSpeechNote("Quiet mode · I’ll answer questions and keep other guidance silent.");
        } else if (packet.action === "pause") {
          speaker.bargeIn();
          setSpeechNote("Paused. Take your time; say “continue” when you’re ready.");
        } else setSpeechNote("");
      }
      if (packet.type === "progress" && packet.state) absorb({state:packet.state,events:packet.events || []});
      if (packet.type === "plan_revision" && packet.state) {
        absorb({state:packet.state,events:[]});
        setSpeechNote("Guide updated to match your correction.");
      }
      if (packet.type === "transcript") {
        detailed = wantsDetail(packet.text);
        callbacks.onTranscript?.(packet.text);
      }
      if (accepted && packet.type === "speech" && packet.text) {
        callbacks.onReplyStart?.();
        const maxSentences = detailed ? 6 : 2, maxChars = detailed ? 900 : 360;
        if (speakRef.current && spokenSentences < maxSentences && spokenChars+packet.text.length <= maxChars) {
          spokenCount++; spokenChars += packet.text.length;
          spokenSentences += (packet.text.match(/[.!?](?:\s|$)/g) || []).length;
          prefetchSpeech(packet.text,signal);
          speaker.say(packet.text,{ ttlMs:detailed ? 45000 : 12000, channel:"conversation", group });
        }
      }
    },callbacks.assistantSpeech || "",view).catch((err) => {
      if (err.status===404 && idRef.current===sessionId) void expireSession();
      throw err;
    });
    if (signal?.aborted || idRef.current !== sessionId || turn!==conversationTurnRef.current || (accepted && turn !== acceptedTurnRef.current)) return null;
    voiceActiveRef.current = false;
    autoSpeechAfter.current=Date.now()+(!wasStarted && answer.state?.guidance_started ? 250 : 1500);
    absorb(answer,{ conversationSpoken:wasStarted });
    speakCommittedNavigation(answer,group,spokenCount>0);
    return answer;
  }

  const referenceRendered = useCallback((reference) => {
    const id = idRef.current;
    if (id && liveRef.current.state?.guidance_started && liveRef.current.state?.step === reference.step) {
      sendReferenceFrame(id,reference).catch((err) => setError(`3D reference: ${err.message}`));
    }
  }, []);

  function mapBoard() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video?.videoWidth || !canvas) return;
    const size=captureSize(video.videoWidth,video.videoHeight,FRAME_MAX_EDGE);
    canvas.width=size.width;canvas.height=size.height;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    calibrationRef.current = true;
    setCalibration({ src: canvas.toDataURL("image/jpeg"), width: canvas.width, height: canvas.height });
  }

  function closeCalibration() {
    calibrationRef.current = false;
    setCalibration(null);
  }

  const state = live.state || { step:1,total:plan.steps.length,finished:false,guidance_started:false };
  const waitingForStart = !state.guidance_started;
  const looking = !waitingForStart && !state.paused && !state.finished && (busy === "look" || state.vision_busy);
  const bar = progress(state);
  const capture = state?.capture;
  const current = state ? plan.steps[Math.min(state.step, plan.steps.length) - 1] : null;
  const verdict = verdictLabel(state);
  const referenceBuild = stepAnimations[state.step] || (generatedReference?.reference_step==null || generatedReference.reference_step===state.step ? generatedReference : null) || (plan.meta?.reference_build?.domain !== "anything" ? plan.meta?.reference_build : null) || (build?.domain !== "anything" ? build : null);
  const circuitBoard = plan.meta?.circuit_view?.board;
  const correctionBox = state?.correction?.box;
  const correction = state?.seen_status === "incorrect" ? live.lines.findLast((line) => line.tone === "fix")?.text : null;


  return (
    <div className="vp-shell lv-shell">
      {obsoletePhotoGuide && <p className="vp-warn" role="alert">This older photo guide lacks the original parts and target images. Return to Project and regenerate it before continuing the assembly.</p>}
      <header className="lv-session-heading">
        <div><p className="workspace-eyebrow">LIVE WORKSPACE</p><h2>{plan.title}</h2></div>
        {sessionId ? <button type="button" className="vp-ghost" onClick={end}>End session</button>
          : <button type="button" className="vp-ghost" onClick={start} disabled={starting || !status?.ready}>
              {starting ? "Opening camera…" : "Enable camera & microphone"}</button>}
      </header>
      <div className="lv-work">
        <div className="lv-camera">
          <div className={`vp-frame lv-frame ${cameraOn ? "" : "off"}`}>
            <video ref={videoRef} muted playsInline aria-label="Your camera"
              />
            {cameraOn && <CorrectionBox correction={state.correction} frameSize={frameSize} />}
            {!cameraOn && <div className="lv-nocam"><span className="lv-camera-glyph" />
              <p>{finished ? "Task complete" : "Your workspace"}</p>
              {!finished && <span>Enable the camera; guidance waits for your start phrase.</span>}
            </div>}
            {showOverlay && <div className="lv-prompter" aria-live="polite" aria-atomic="true">
              <div className="lv-prompter-copy">
                <span className="lv-prompter-step">{waitingForStart ? "READY WHEN YOU ARE" : finished ? "Complete" : `Step ${state.step} / ${state.total}`}</span>
                <p className="lv-prompter-instruction">{waitingForStart ? "Say “OK Jarvis, let’s start.”" : finished ? (plan.meta?.incomplete_target || ["partial","needs_review"].includes(plan.meta?.guide_status) ? "These draft steps are done." : "All steps complete. Nicely done.") : current?.instruction}</p>
                {state.completion?.pending && <p className="lv-transition-status">{autoAdvance ? "Verified · announcing the next step" : "Looks ready · say “next step” when you’re ready"}</p>}
                {!state.completion?.pending && state.completion?.confirmed_views > 0 &&
                  <p className="lv-transition-status">Checking the result again before moving on…</p>}
                {state.view_hint && <p className="lv-view-hint">{state.view_hint}</p>}
                {!state.view_hint && state.verification_reason==="completion_not_visually_proven" &&
                  <p className="lv-view-hint">Still checking the required details; this step has not been confirmed.</p>}
                {correction && <div className="lv-prompter-correction"><span>Adjustment</span><p>{correction}</p></div>}
              </div>
            </div>}
            {!waitingForStart && <div className={`lv-mini-reference ${referenceBuild?.animation ? "is-animation" : ""}`} aria-label="3D task animation">
              {!referenceBuild?.animation && <span>3D reference · {referenceLoading ? "generating" : referenceError ? "unavailable" : `step ${state.step || 1}`}{referenceBuild?.illustrative ? " · illustrative" : ""}</span>}
              {referenceBuild ? <Viewer build={referenceBuild} step={state.step} highlight onReferenceFrame={referenceRendered}
                label="Expected geometry for this live step" />
                : plan.meta?.circuit_view ? <CircuitView view={plan.meta.circuit_view} step={state.step} title="This step" />
                : <div className="lv-reference-empty">
                    <p>{referenceLoading ? `Generating step ${state.step} animation · ${state.animations_ready || 0}/${state.animations_total || plan.steps.length} ready` : referenceError || "No 3D model has been attached to this task yet."}</p>
                    <button type="button" disabled={!sessionId || referenceLoading} onClick={loadReference}>
                      {referenceLoading ? "Generating…" : "Generate 3D reference"}
                    </button>
                  </div>}
            </div>}
            <div className="lv-feed-label"><span className={cameraOn ? "is-live" : ""} />{cameraOn ? "LIVE" : "STANDBY"}</div>
          </div>
          <canvas ref={canvasRef} hidden />
          <p className={`lv-verdict ${verdict.tone}`} role="status" aria-busy={Boolean(looking || busy === "say")}>
            <span className={looking || busy === "say" ? "jarvis-spinner" : "tp-light"} aria-hidden="true" />{busy === "say" ? "Preparing a reply…" : looking ? "Looking at your build…" : waitingForStart ? "Waiting for your start phrase" : verdict.text}
          </p>
          {state.seen && <p className="vp-caption">Jarvis saw: {state.seen}</p>}
          <p className="vp-caption lv-capture-status" role="status">{cameraOn
            ? `${framesSent} frames received · ${capture?.selected || 0} selected · ${capture?.duplicates_skipped || 0} unchanged skipped`
            : "Camera paused"}</p>
          {capture && cameraOn && <p className="vp-caption">{{
            waiting_for_stillness: "Waiting for movement to settle",
            waiting_for_focus: "Waiting for a clearer view",
            collecting: "Collecting recent frames",
            no_relevant_change: "No relevant change since the last check",
            selected_clear_frame: "Clear frame selected for review",
          }[capture.reason]}</p>}
          {cameraNote && <p className="vp-caption lv-note">{cameraNote}</p>}
          <div className="lv-camera-controls">
            <button type="button" className="vp-ghost" onClick={cameraOn ? stopCamera : startCamera} disabled={finished}>
              {cameraOn ? "Pause camera" : "Enable camera"}
            </button>
            <label>Review interval <select aria-label="Automatic check interval" value={checkInterval}
              onChange={(event) => setCheckInterval(Number(event.target.value))}>
              {[3, 5, 10, 15].map((seconds) => <option key={seconds} value={seconds}>{seconds}s</option>)}
            </select></label>
            <label className="lv-check"><input type="checkbox" checked={showOverlay}
              onChange={(event) => setShowOverlay(event.target.checked)} /> Show instructions</label>
          </div>
          {cameraOn && circuitBoard?.columns > 0 && <div className="tp-row">
            <button type="button" className="vp-ghost" disabled={Boolean(busy)} onClick={mapBoard}>
              {state?.fast ? "Remap breadboard" : "Map breadboard"}
            </button>
            <span>{state?.fast ? "Fast board checks enabled" : "Map the holes to enable fast checks"}</span>
          </div>}
          {calibration && <BoardCalibration capture={calibration} boardType={plan.meta.circuit?.board || "breadboard_half"}
            columns={circuitBoard.columns} onClose={closeCalibration}
            onSave={async (board) => absorb(await calibrateBoard(sessionId, board))} />}
          <p className="vp-caption">
            Collecting recent frames. Clear, settled changes are selected automatically.
          </p>
        </div>

        <div className="lv-side">
          <section>
            {waitingForStart && <button className="vp-go" type="button" disabled={!sessionId || Boolean(busy)}
              onClick={async () => {
                voiceActiveRef.current = false;
                autoSpeechAfter.current = 0;
                await act("start", () => beginGuidance(sessionId));
              }}>Start guidance</button>}
            {state.guidance_started && <div className="lv-pace-controls">
              <button className="vp-ghost" type="button" disabled={Boolean(busy) || state.step<=1} onClick={async()=>{
                speaker.bargeIn();
                await act("back",()=>previousStep(sessionId,state.step));
                if(!cameraOn) await startCamera();
              }}>Previous step</button>
              <button className="vp-ghost" type="button" onClick={() => {
                speaker.bargeIn();
                act("pace",() => setGuidancePace(sessionId,state.paused ? "resume" : "pause"));
              }}>{state.paused ? "Resume guidance" : "Pause guidance"}</button>
              <label><input type="checkbox" checked={autoAdvance} onChange={(e) => setAutoAdvance(e.target.checked)} /> Advance automatically</label>
              {state.paused && <p>Paused · your current step is saved.</p>}
            </div>}
            <h2>{waitingForStart ? "Ready" : finished ? "Finished" : `Step ${state.step} of ${state.total}`}</h2>
            <div className="vp-stepbar" role="progressbar" aria-label="Steps done" aria-valuemin={0}
                 aria-valuemax={bar.total} aria-valuenow={bar.done}>
              <i style={{ width: `${bar.percent}%` }} />
            </div>
            {!finished && current && (
              <>
                <h3 className="lv-current-title">{current.title}</h3>
                {stepReview(current) && <p className="vp-warn">Review this connection before automatic verification. {(referenceData(current).review_issues || []).join(" ")}</p>}
                <p className="tp-expect">{current.expected_result}</p>
                {stepFitNote(current) && <p className="vp-caption">Inferred connection · {stepFitNote(current)}</p>}

              </>
            )}
            {!finished && (
              <button type="button" className="vp-ghost" onClick={async () => {
                beginUserSpeech();
                await interruptBarrierRef.current;
                voiceActiveRef.current=false;
                autoSpeechAfter.current=Date.now()+1500;
                await act("confirm",() => confirmStep(sessionId,state.step));
              }} disabled={Boolean(busy) || waitingForStart}>
                {state.completion?.pending ? "Continue" : "Mark step complete"}
              </button>
            )}
          </section>

          <section>
            {plan.meta?.guide_status === "partial" && <p className="vp-warn">Partial guide · some part connections are unresolved. Completing these steps does not finish the target build.</p>}
            <h3 className="vp-group">Conversation</h3>
            <div className="vp-actions">
              <button type="button" className="vp-ghost" disabled={!savedTranscript.length} onClick={async () => {
                try { await navigator.clipboard.writeText(transcriptText(savedTranscript)); setTranscriptNote("Transcript copied."); }
                catch { setTranscriptNote("Copy was unavailable. Use Download transcript."); }
              }}>Copy transcript</button>
              <button type="button" className="vp-ghost" disabled={!savedTranscript.length} onClick={() => {
                const url = URL.createObjectURL(new Blob([transcriptText(savedTranscript)], { type: "text/plain" }));
                const link = document.createElement("a"); link.href = url; link.download = "jarvis-transcript.txt"; link.click();
                setTimeout(() => URL.revokeObjectURL(url), 1000);
              }}>Download transcript</button>
            </div>
            {transcriptNote && <p role="status">{transcriptNote}</p>}
            <p className="vp-caption">Saved on this browser across restarts. Copy or download includes the full history.</p>
            <ol className="lv-log" ref={logRef} role="log" aria-live="polite" aria-label="Conversation with Jarvis">
              {savedTranscript.map((line) => (
                <li key={line.id} className={`lv-line ${line.who} ${line.tone}`}>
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
              <button type="button" className="vp-ghost" onClick={() => {
                setSpeechNote(""); speaker.bargeIn(); speaker.say("Jarvis audio is working.");
              }}>Test voice</button>
              <button type="button" className="vp-ghost" onClick={() => {
                speaker.bargeIn();
                discardPreparedSpeech();
                const turn = ++conversationTurnRef.current;
                acceptedTurnRef.current = turn;
                if (idRef.current) interruptConversation(idRef.current,turn);
              }}>Stop speaking</button>
              <label className="lv-check">
                <input type="checkbox" checked={speak} onChange={(e) => setSpeak(e.target.checked)} />
                Spoken guidance
              </label>
            </div>
            {speechNote && <p className="vp-caption" role="alert">{speechNote}</p>}
            {visible && <VoiceBar key={sessionId || "standby"} autoStart={Boolean(sessionId)} onAudio={askAudio} onListeningChange={voiceActivity} onSpeechStart={beginUserSpeech}
              enabled={Boolean(sessionId) && !busy} context={current?.reference || current?.instruction || ""} />}
          </section>
        </div>
      </div>
    </div>
  );
}


// Outline where Jarvis saw the mistake. The box is in the pixels of the frames sent to the server; the
// SVG uses the same coordinates and "slice", which crops exactly like the video's object-fit: cover.
function CorrectionBox({ correction, frameSize }) {
  const box = correction && correction.box;
  if (!box || box.length !== 4 || !frameSize.height || !frameSize.width) return null;
  const [x0, y0, x1, y1] = box;
  return (
    <svg className="lv-correction" viewBox={`0 0 ${frameSize.width} ${frameSize.height}`} preserveAspectRatio="xMidYMid slice"
         aria-label={correction.say ? `Fix here: ${correction.say}` : "Fix here"} role="img">
      <rect x={x0} y={y0} width={Math.max(1, x1 - x0)} height={Math.max(1, y1 - y0)} rx="6" />
    </svg>
  );
}
