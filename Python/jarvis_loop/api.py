"""The live loop over HTTP, so the web page can run it with the browser's camera and microphone.

Registered in Python/server.py:

    from jarvis_loop.api import loop_bp
    app.register_blueprint(loop_bp)

A *session* is one task being followed: a TaskInstructions plan, a PlanPipeline and a LoopEngine.
The page creates one, then keeps sending what it sees and hears; every answer carries the events
the loop produced (what JARVIS says), in the same shape the console and the JSON-lines log use.

GET    /api/loop/status                    {"ready": bool, "message": str}   can a session be started?
POST   /api/loop/sessions                  {"plan": {...TaskInstructions...}, "board": {...}?}
           201: {"id", "state", "events"}  the events are the intro and step 1
           400 not a usable plan or board, 503 no GEMINI_API_KEY (the vision model judges every step)
           optional "board": {"corners": [[x, y] x4], "image_size": [w, h], "board": "breadboard_half"}
           (image positions of holes a1, aN, jN, j1; see jarvis_loop.board). With a breadboard plan
           (made by jarvis_circuit) this turns on the fast hole-level board check.
           Otherwise the scene watcher is on (jarvis_loop.scene; "watch": false turns it off): the model
           is asked only when the view changed, sees what changed before and now, and a mistake it
           finds carries "correction": {"say", "box", "confidence"} (the box is where it changed).
POST   /api/loop/sessions/<id>/frame       multipart "frame" (a JPEG or PNG from the camera);
                                           "check"=1 makes JARVIS look now instead of waiting
                                           for the table to settle
POST   /api/loop/sessions/<id>/say         {"text": "is this right?"}
POST   /api/loop/sessions/<id>/audio       multipart "audio" (a recording); transcribed with Whisper,
                                           then handled like /say. The answer also has "text".
POST   /api/loop/sessions/<id>/confirm     the user says the step is done
GET    /api/loop/sessions/<id>             {"state", "events"}: every event so far (?after=N for newer ones)
DELETE /api/loop/sessions/<id>

Each of the POSTs on a session answers {"events": [...], "state": {...}}.
state:  {"id", "title", "step", "total", "finished", "judge", "advisor", "looks",
         "seen": what the vision model last saw, "seen_status": its verdict,
         "fast": the board check is on, "watch": the scene watcher is on,
         "correction": the current fix with its box, or null}
event:  {"seq", "kind", "t", "step", "text", "status", "trigger", "source", "detail", "timings_ms",
         "correction"}
        kind is note | step | status | advice | user | finished | warning.
        A board-check mistake is an "advice" event (trigger "vision", source "board check") whose text
        is the fix to say, plus "correction": {"part", "pin", "seen_at", "should_be", "say",
        "box": [x0, y0, x1, y1] in the frame's pixels, "confidence"}.

Sessions live in this process's memory: at most MAX_SESSIONS, dropped after SESSION_TTL
seconds without a request. One server process only.

The vision model never holds up a frame POST: its looks run on a worker thread (``background_judging``),
under the session lock when they report back. What they produce is added to the session's events and
returned with the next answer the page gets (any POST on the session, or GET), so the page needs no
new polling: it already sends a frame every second. Answers may repeat events already sent; the page
skips those by ``seq``.
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from flask import Blueprint, jsonify, request

from jarvis_instructions.models import TaskInstructions

from .engine import LoopEngine, LoopEvent
from .plan import PlanPipeline, plan_intro, usable


def _make_fast(plan: TaskInstructions, board: Any, watch: bool = True) -> Any:
    """The board check for a breadboard plan with a mapped board; otherwise the scene watcher (what
    changed in the view, for any task) unless ``watch`` is false. Raises ValueError for a bad board."""
    if board is not None:
        from .board import BoardGrid
        from .fastcheck import FastChecker

        fast = FastChecker.for_plan(plan, BoardGrid.from_dict(board))
        if fast is not None:
            return fast
    return _make_watcher() if watch else None


def _make_watcher() -> Any:
    from .scene import SceneWatcher
    return SceneWatcher()

loop_bp = Blueprint("loop", __name__, url_prefix="/api/loop")

MAX_SESSIONS = 8
SESSION_TTL = 30 * 60.0
MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_SPEECH_CHARS = 500


def _make_judge() -> Any:
    from .live import make_judge
    return make_judge()


def _make_advisor() -> Any:
    from .live import make_advisor
    return make_advisor()


def _make_gate() -> Any:
    from jarvis_vision.preprocess import FrameGate
    # The page sends about four frames a second: three quiet ones (~0.75 s) mean the table has settled.
    return FrameGate(still_frames=3)


def _transcribe(recording: Any) -> str:
    data = recording.read()
    if data[:4] == b"RIFF":
        from jarvis_audio.speech import transcribe as transcribe_wav
        from jarvis_vision.gemini import GeminiRecognizer
        client = GeminiRecognizer()
        if client.api_key:
            return transcribe_wav(client, data, "audio/wav")
    from jarvis_vision.audio_narration import transcribe_audio
    return transcribe_audio(io.BytesIO(data))


# Replaceable (tests, another model) without touching the routes.
judge_factory: Callable[[], Any] = _make_judge
advisor_factory: Callable[[], Any] = _make_advisor
gate_factory: Callable[[], Any] = _make_gate
transcribe: Callable[[Any], str] = _transcribe
clock: Callable[[], float] = time.monotonic
background_judging = True    # model looks on a worker thread; False: inside the request (tests)
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="jarvis-judge")


class Session:
    def __init__(self, plan: TaskInstructions, judge: Any, advisor: Any, gate: Any, fast: Any = None, capture_interval: Any = None) -> None:
        self.id = uuid.uuid4().hex
        from jarvis_vision.visual_context import load_visual_context
        from jarvis_vision.project_facts import load_project_facts
        original_views=load_visual_context(plan.meta)
        if len(original_views)>=2:
            facts=load_project_facts([(view["data"],view["mime"]) for view in original_views[:2]])
            if facts:
                plan.meta["user_confirmed_facts"]=list(plan.meta.get("user_confirmed_facts") or [])
                for fact in facts:
                    if fact not in plan.meta["user_confirmed_facts"]:plan.meta["user_confirmed_facts"].append(fact)
        self.plan = plan
        self.judge, self.advisor = judge, advisor
        self.events: List[Dict[str, Any]] = []
        self.conversation_turn = 0
        self.client_turn = 0
        self._state_revision = 0
        self.geometry_error = ""
        self.quiet_mode = False
        self.user_turn_until = 0.0
        self.paused = False
        self.pause_reason = None
        self.advance_requested = False
        self.last_progress = None
        self.last_question = None
        self.geometry_model = None
        self.geometry_steps = {}
        self.geometry_batch_running = False
        self.latest_frame = None
        self.latest_frame_at = None
        self.delivered = 0          # events[:delivered] have been in an answer
        self.lock = threading.Lock()
        self.started = self.touched = clock()
        runner = None
        if background_judging:
            from .background import JudgeRunner
            runner = JudgeRunner(self._deliver, _executor)
            if hasattr(judge,"prepare"):
                _executor.submit(judge.prepare,plan)
        watching=getattr(fast,"crop_kind",None)=="scene"
        collector = None
        if capture_interval is not None:
            from .collection import FrameCollector
            collector = FrameCollector(gate, capture_interval)
        self.pipeline = PlanPipeline(plan, judge, gate=None if collector else gate,
                                     fast=fast, runner=runner, collector=collector,
                                     defer_advance=background_judging,
                                     completion_confirmations=2 if background_judging else 1,
                                     min_interval=1.0 if watching else 4.0)
        self.engine = LoopEngine(self.pipeline, advisor, outputs=[self._record], intro=plan_intro(plan),
                                 finished_text=("You’ve reached the end of this guide."
                                     if plan.meta.get("guide_status") in ("partial", "needs_review") or plan.meta.get("incomplete_target") else "Task complete. Nice work!"), history_size=20)

    def _deliver(self, job: Any, verdict: Any, error: Any) -> None:
        """A background model answer: back into the engine under the session lock."""
        with self.lock:
            collector=self.pipeline.collector
            changed=collector is not None and not collector.selected_is_current(self.latest_frame)
            if changed:
                collector.stale_results+=1
                collector.reason="workspace_changed_during_check"
                collector.invalidate()
                self.pipeline.request_check()
            if changed or self.paused or job.settle_id<self.pipeline._settle_id:
                self.pipeline.accept(job,None,round(clock()-self.started,2))
                return
            self.engine.on_judgement(job, verdict, error, round(clock() - self.started, 2))

    def unsent(self, before: int) -> List[Dict[str, Any]]:
        """Events for an answer: those since ``before`` plus any background ones not yet sent."""
        fresh = self.events[min(before, self.delivered):]
        self.delivered = len(self.events)
        return fresh

    def _record(self, event: LoopEvent) -> None:
        self.events.append({"seq": len(self.events) + 1, "client_turn":self.client_turn, **event.to_dict()})

    def now(self) -> float:
        self.touched = clock()
        return round(self.touched - self.started, 2)

    def state(self) -> Dict[str, Any]:
        self._state_revision += 1
        last = self.pipeline.last_judgement
        from jarvis_vision.part_facts import step_needs_review
        return {
            "id": self.id, "title": self.plan.title, "step": self.pipeline.step,
            "guidance_started":self.engine._started,
            "revision":self._state_revision,
            "plan_revision":self.plan.meta.get("live_plan_revision",0),
            "plan":self.plan.to_dict() if self.plan.meta.get("live_plan_revision") else None,
            "geometry_building":self.geometry_steps.get(self.pipeline.step,{}).get("status") in ("queued","building"),
            "geometry_error":self.geometry_steps.get(self.pipeline.step,{}).get("error", ""),
            "animations_ready":sum(item.get("status")=="ready" for item in self.geometry_steps.values()),
            "animations_total":len(self.plan.steps),
            "animation_status":{str(step):item.get("status","idle") for step,item in self.geometry_steps.items()},
            "quiet_mode":self.quiet_mode,
            "paused":self.paused,
            "pause_reason":self.pause_reason,
            "advance_requested":self.advance_requested,
            "last_progress":self.last_progress,
            "step_action":"next" if self.pipeline.pending_completion is not None else "stay",
            "geometry_model":self.geometry_model,
            "total": len(self.plan.steps), "finished": self.pipeline.finished,
            "judge": getattr(self.judge, "name", "vision model"),
            "advisor": getattr(self.advisor, "name", None) if self.advisor is not None else None,
            "looks": self.pipeline.checks + self.pipeline.fast_checks,
            "vision_busy": bool(self.pipeline._pending or self.pipeline._confirm_pending),
            "verification_reason":getattr(last,"reason",None),
            "review_required":step_needs_review(self.plan.steps[self.pipeline.step - 1]),
            "verification_checks":getattr(last,"verification_checks",[]) if last else [],
            "placement_observation":getattr(last,"placement_observation",{}) if last else {},
            "seen": last.seen if last is not None else "",
            "seen_status": last.status.value if last is not None else None,
            "fast": self.pipeline.fast is not None and getattr(self.pipeline.fast, "crop_kind", "board") == "board",
            "watch": getattr(self.pipeline.fast, "crop_kind", None) == "scene",
            "capture": self.pipeline.collector.state() if self.pipeline.collector else None,
            "view_hint": getattr(last, "view_hint", None) if last else None,
            "completion": {"confirmed_views":self.pipeline.completion_count,
                "required_views":self.pipeline.completion_confirmations,
                "pending":self.pipeline.pending_completion is not None,
                "speech":self.pipeline.pending_speech},
            "correction": last.correction if last is not None and last.status.value == "incorrect" else None,
        }


_sessions: Dict[str, Session] = {}
_sessions_lock = threading.Lock()


def _error(message: str, status: int):
    return jsonify({"error": message}), status


def _find(session_id: str) -> Optional[Session]:
    with _sessions_lock:
        return _sessions.get(session_id)


def _store(session: Session) -> None:
    with _sessions_lock:
        now = clock()
        for sid in [sid for sid, s in _sessions.items() if now - s.touched > SESSION_TTL]:
            del _sessions[sid]
        while len(_sessions) >= MAX_SESSIONS:  # the longest-idle one makes room
            del _sessions[min(_sessions, key=lambda sid: _sessions[sid].touched)]
        _sessions[session.id] = session


def _act(session_id: str, action: Callable[[Session, float], Any], extra: Optional[Dict[str, Any]] = None):
    """Run one engine call on the session and answer with the events it produced."""
    session = _find(session_id)
    if session is None:
        return _error("no such session (it may have expired); start again", 404)
    with session.lock:
        before = len(session.events)
        action(session, session.now())
        return jsonify({"events": session.unsent(before), "state": session.state(), **(extra or {})})


@loop_bp.get("/status")
def status():
    try:
        judge = judge_factory()
    except RuntimeError as exc:
        return jsonify({"ready": False, "message": f"Live guidance is off: {exc}"})
    return jsonify({"ready": True, "message": f"Ready. Steps are checked by {getattr(judge, 'name', 'the vision model')}."})


@loop_bp.post("/sessions")
def create_session():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("plan"), dict):
        return _error('JSON body with a "plan" object (TaskInstructions) is required', 400)
    try:
        plan = usable(TaskInstructions.from_dict(payload["plan"]))
    except ValueError as exc:  # InstructionFormatError is one
        return _error(f"not a usable plan: {exc}", 400)
    try:
        fast = _make_fast(plan, payload.get("board"), bool(payload.get("watch", True)))
    except (ValueError, TypeError) as exc:
        return _error(f"not a usable board: {exc}", 400)
    try:
        judge = judge_factory()
    except RuntimeError as exc:
        return _error(f"the vision model is not available: {exc}", 503)
    try:
        advisor = advisor_factory() if payload.get("advisor", True) else None
    except RuntimeError:
        advisor = None  # the rules word the advice instead
    capture = payload.get("capture")
    interval = None
    if capture is not None:
        try:
            interval = float(capture["interval_s"])
            if not 1 <= interval <= 60:
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            return _error("capture.interval_s must be between 1 and 60 seconds", 400)
    resume_step=payload.get("start_step",1)
    if type(resume_step) is not int or not 1<=resume_step<=len(plan.steps):
        return _error("start_step must identify an existing instruction",400)
    session = Session(plan, judge, advisor, gate_factory(), fast, interval)
    session.pipeline.step=resume_step
    session.quiet_mode=payload.get("quiet_mode") is True
    with session.lock:
        if not payload.get("start_paused",False):
            session.engine.start(0.0)
        _store(session)
        session.delivered = len(session.events)
        return jsonify({"id": session.id, "state": session.state(), "events": list(session.events)}), 201


def _begin_guidance(session):
    before = len(session.events)
    if not session.engine._started:
        now = session.now()
        session.pipeline._step_entered_at = now
        session.paused = False
        session.pause_reason = None
        session.engine.start(now)
    return {"state": session.state(), "events": session.unsent(before)}


@loop_bp.post("/sessions/<session_id>/start")
def begin_guidance(session_id):
    session = _find(session_id)
    if session is None:
        return _error("no such session", 404)
    with session.lock:
        return jsonify(_begin_guidance(session))


@loop_bp.get("/sessions/<session_id>")
def get_session(session_id: str):
    session = _find(session_id)
    if session is None:
        return _error("no such session (it may have expired); start again", 404)
    try:
        after = max(0, int(request.args.get("after", 0)))
    except ValueError:
        return _error("after must be a number", 400)
    with session.lock:
        session.now()
        return jsonify({"state": session.state(), "events": session.events[after:]})


@loop_bp.delete("/sessions/<session_id>")
def delete_session(session_id: str):
    with _sessions_lock:
        found = _sessions.pop(session_id, None)
    return ("", 204) if found is not None else _error("no such session", 404)


@loop_bp.post("/sessions/<session_id>/frame")
def frame(session_id: str):
    upload = request.files.get("frame")
    data = upload.read(MAX_FRAME_BYTES + 1) if upload is not None else request.get_data(cache=False)
    if not data:
        return _error('a "frame" image upload is required', 400)
    if len(data) > MAX_FRAME_BYTES:
        return _error("frame too large (8 MB max)", 413)
    try:
        from jarvis_vision.preprocess import load_image
        image = load_image(data)
    except ImportError:
        return _error("opencv-python-headless is not installed on the server", 503)
    except ValueError as exc:
        return _error(str(exc), 400)
    look_now = (request.form.get("check") or request.args.get("check") or "") in ("1", "true", "yes")

    def act(session: Session, t: float) -> None:
        session.latest_frame = image.copy()
        session.latest_frame_at = clock()
        interval = request.form.get("interval_s")
        if interval and session.pipeline.collector:
            try:
                seconds = float(interval)
                if 1 <= seconds <= 60:
                    session.pipeline.collector.interval = seconds
            except ValueError:
                pass
        if look_now and session.pipeline.collector is None:
            session.pipeline.request_check()
        if not session.paused and clock()>=session.user_turn_until:
            session.engine.on_frame(image, t)
            session.engine.tick(t)

    return _act(session_id, act)


@loop_bp.post("/sessions/<session_id>/board")
def calibrate_board(session_id: str):
    session = _find(session_id)
    if session is None:
        return _error("no such session", 404)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "board" not in payload:
        return _error('JSON body with a "board" field is required', 400)
    try:
        fast = _make_fast(session.plan, payload["board"])
    except (ValueError, TypeError, KeyError) as exc:
        return _error(f"not a usable board: {exc}", 400)
    if payload["board"] is not None and fast is None:
        return _error("This plan has no breadboard circuit to calibrate.", 400)
    def apply(session: Session, t: float) -> None:
        session.pipeline.fast = fast
        session.pipeline._settle_id += 1
        session.pipeline.request_check()
        session.pipeline.last_judgement = None
        session.pipeline.last_fast = None
    return _act(session_id, apply)


def _conversation_snapshot(session, *, compact=False):
    from .plan import encode_frame
    step_index = session.pipeline.step
    step = session.plan.steps[min(step_index, len(session.plan.steps)) - 1]
    context = (f"Task: {session.plan.title}. Goal: {session.plan.goal}. "
               f"Current step number {step_index}; proposed action: {step.instruction}. "
               f"Expected appearance: {step.expected_result}.\n{step.reference}")
    if getattr(step,"pick_up",""):
        context += "\nPiece selection from the planner: " + step.pick_up
    if getattr(step,"placement",""):
        context += "\nPlacement from the planner (check against the reference): " + step.placement
    if not session.engine._started:
        context += ("\nGUIDANCE HAS NOT STARTED. Listen and answer preparation questions about this selected "
            "project. Do not ignore the question or require the start phrase merely to answer. Do not "
            "ask what project to create. Use step_action:stay; the start phrase begins the actual "
            "walkthrough separately. Explain the first action when asked, without starting it.")
    context += f"\nGuidance paused: {session.paused}. Questions stay on the current step. Clear reports that the action is done can confirm it in ordinary language; the server commits any move and supplies the destination instruction."
    context += ("\nOnly the verifier can claim camera-verified completion. A clear user report can instead "
                "provide user confirmation and move on; do not require command wording. Do not certify "
                "a fold direction or hidden connection from the user's report alone. A 3D target is "
                "illustrative and is not camera evidence.")
    if session.pipeline.finished:
        context += ("\nThe guide has run out of steps. The last planned action above has already been "
            "traversed and is NOT an unfinished action to repeat. There is no next numbered step. "
            "Ending a draft does not prove the target is unfinished or finished. Compare the current "
            "view to the reference when asked, and report only a specifically visible missing part. "
            "Use step_action:stay for completion questions. Answer the user's current question using the "
            "camera and reference; do not repeat the end-of-guide announcement as an answer. "
            "Do not assert that more assembly is needed solely because the guide was labeled partial. "
            "If the guide is partial, do not claim that the reference build is finished. Do not "
            "ask to show the build or reference again when those images are already supplied.")
    from jarvis_vision.part_facts import step_needs_review
    if step_needs_review(step):
        context += ("\nIMPORTANT: The current attachment needs resolution. Separate WHERE the piece belongs "
            "in the target from HOW its hidden connectors fit. A hidden bottom face does not by itself "
            "make the target position unknown. When asked where or how to place it, answer using "
            "visible target landmarks, the destination piece and the required orientation. Do not "
            "replace that explanation with a generic request to show connection faces. Never demand "
            "an underside view merely to explain a location visible in the target. Do not guess stud "
            "rows when the target does not establish them; ask about the particular target area "
            "instead. Treat the proposed action as a hypothesis and reconsider specific "
            "contradictions. Answer questions using actual original/current images "
            "and the specific review_issues in its reference. Do not insist on the proposed front/back, "
            "surface or motion. A correction from the user requires reconsideration, not defending the plan. "
            "When a new view establishes a usable action, include plan_revision with specific current-view "
            "evidence to resolve this step, even if its wording stays similar. Stay on the same step while "
            "resolving it. Showing the parts, being ready, or saying here you go is not assembly completion. "
            "The review flag itself is never a reason to request another view. If the parts or "
            "connection faces are already visible, use the current image instead of requesting them again. "
            "For questions about four versus eight studs, distinguish the TOTAL bumps on a 2x4 piece "
            "(eight) from how many the target overlap actually uses. Dimensions alone do not prove "
            "the overlap: use reference edges and visible placement, and do not invent that number. "
            "An acknowledged instruction is not evidence that a different placement is required. "
            "If you have already asked for a view, answer from the new image rather than repeating the same "
            "request; if a feature is still hidden, name that specific feature in a different useful question. "
            "If a replacement join is established, use plan_revision to change it; otherwise explain the "
            "specific uncertainty and ask one useful question. Do not announce review or uncertainty status aloud. Ask the specific question needed to resolve it instead.")
    if session.plan.meta.get("user_confirmed_facts"):
        context += "\nUSER-CONFIRMED ORIENTATION/IDENTITY: " + json.dumps(session.plan.meta["user_confirmed_facts"]) + ". These override older guessed scan names. Do not reverse these roles."
    dispute=getattr(session,"fit_dispute",None)
    if dispute and dispute["step"]==step_index:
        context += ("\nDISPUTED FIT CLAIM. The user said: " + json.dumps(dispute["words"]) +
            ". Your earlier fit/alignment claim is unverified. Do not repeat it as fact or insist on "
            "undoing the join. Reconsider from current evidence; one targeted seam view is enough. "
            "The user can confirm a completed action conversationally, distinct from camera verification.")
        if dispute.get("reported_done"):
            context += "\nThe user reports that the current action is already done. Do not repeat that action; describe the visible result or ask one concrete check question. This report alone is not camera verification."
    question=getattr(session,"last_question",None)
    if question and question["step"]==step_index and session.now()-question["at"]<45:
        context += "\nRECENT CONVERSATIONAL QUESTION (dialogue context only, not physical evidence): " + question["text"]
    context += "\nAvailable materials: " + ", ".join(
        f"{m.quantity} {m.name}".strip() for m in session.plan.materials)
    context += "\nSafety notes: " + "; ".join(session.plan.safety_notes)
    context += ("\nLIVE ACTION SCOPE: Only the current step is available for procedural guidance. "
        "Do not invent the next action, announce another connection, or use earlier assistant messages "
        "as instructions. The server handles next/back and supplies the destination instruction when "
        "it commits the transition. Explain or clarify THIS action; any correction must update it "
        "through plan_revision. Never give a future physical action while the displayed step stays unchanged.")
    if session.pipeline.last_judgement:
        observed = session.pipeline.last_judgement
        context += (f"\nHistorical verifier hypothesis (not current camera evidence), at step {observed.step}: {observed.seen}. "
                    f"Status: {observed.status.value}. Completion pending: {session.pipeline.pending_completion is not None}. Direction verified: {getattr(observed,'direction_verified',False)}. "
                    f"Problem: {getattr(observed, 'problem', None)}. "
                    f"Suggested correction: {getattr(observed, 'fix', None)}.")
    if session.pipeline.last_judgement and getattr(session.pipeline.last_judgement,"placement_observation",None):
        context += ("\nINDEPENDENT OBSERVATION OF THE LAST SELECTED FRAME (separate from the plan; historical if the current image has changed): " +
            json.dumps(session.pipeline.last_judgement.placement_observation) +
            ". Do not repeat a gap, rotation or wrong-piece claim contradicted by these observations. "
            "If the joint contact is unknown, ask a concrete view question; do not prescribe a guessed repositioning.")
    history = [{"role": "user" if role == "user" else "model", "text": text}
               for role, text in list(session.engine.history)[-16:]]
    if session.plan.meta.get("visual_context"):
        # Earlier assistant guesses are not a source of physical geometry or a second recipe.
        history=[entry for entry in history if entry["role"]=="user"]
    image = None
    if session.latest_frame is not None and clock() - session.latest_frame_at < 3:
        context += "\nCurrent camera image age: %.1f seconds. Directions refer to image coordinates, not the user's body." % (clock() - session.latest_frame_at)
        image = encode_frame(session.latest_frame, max_side=1600)
    else:
        context += "\nNo recent camera view is available. Ask them to enable the camera if a visual answer is needed."
    reference = getattr(session.pipeline,"reference_image",None)
    if (image is not None and reference and reference[0] == step_index
            and not session.plan.meta.get("reference_build", {}).get("illustrative")):
        image = [image,encode_frame(reference[1],max_side=768)]
    from jarvis_vision.visual_context import load_visual_context
    references = load_visual_context(session.plan.meta)
    if references and image is not None:
        from .camera_details import current_views
        observation=getattr(session.pipeline.last_judgement,"placement_observation",None)
        from .placement_evidence import connection_for
        views = current_views(session.latest_frame,session.pipeline._look_box,observation,
            include_details=bool(connection_for(session.plan,step_index)))
        # Keep current overview + contact details and original source/target. Full multi-view
        # verification remains on the independent camera path rather than every voice reply.
        image = (views[:3] + references[:2]) if compact else views + references
        context += "\nOriginal parts and target photos accompany this turn. Check module identity against them; the generated instructions may be wrong. Do not defend a plan that contradicts those images."
    elif references:
        image=references[:2] if compact else references
        context += ("\nOriginal parts and target photos are available even though there is no current "
            "camera frame. Use them to explain intended placement. They are historical references, "
            "not evidence of what the user has completed now.")
    return step_index, context, history, image


def _converse(session_id, question=None, audio_data=None):
    """Snapshot context under the lock; let the camera continue while the model answers."""
    from jarvis_audio import speech
    from jarvis_vision.gemini import GeminiRecognizer, GeminiError

    session = _find(session_id)
    if session is None:
        return _error("no such session", 404)
    with session.lock:
        from .disputes import note_dispute
        if question:
            note_dispute(session,question)
            from .part_identity import note_role_correction
            note_role_correction(session,question)
        step_index, context, history, image = _conversation_snapshot(session)
        session.conversation_turn += 1
        turn = session.conversation_turn
    client = GeminiRecognizer(retries=0)
    if not client.api_key:
        return None  # retain the configured advisor/transcriber path for other providers
    from jarvis_vision.llm_guidance import make_client
    client = make_client(timeout=20, retries=0)
    navigation={"step_action":"stay","basis":"none","from_step":step_index}
    try:
        if audio_data is not None:
            question, reply = speech.ask_audio(client, audio_data, "audio/wav", context,
                                               history, image=image, conversational=True)
        else:
            from .part_identity import part_question_reply
            direct_explanation=speech.step_question_reply(session.plan,question) or part_question_reply(session.plan,step_index,question)
            if direct_explanation is not None:
                generated={"reply":direct_explanation,"step_action":"stay"}
            else:
                generated = speech.answer_with_view(client, question, context, history, image,with_navigation=True)
            reply=generated["reply"];navigation=generated
    except (GeminiError, ValueError) as exc:
        return _error(f"Could not answer: {exc.friendly() if isinstance(exc, GeminiError) else exc}", 502)
    with session.lock:
        if _find(session_id) is not session:
            return _error("no such session", 404)
        if turn != session.conversation_turn:
            return _error("This response was interrupted by a newer turn.", 409)
        if session.pipeline.step!=step_index:
            from jarvis_vision.part_facts import reviewed_step_speech
            reply=reviewed_step_speech(session.plan.steps[session.pipeline.step-1])
            navigation={"step_action":"stay"}
        from jarvis_audio.speech import asks_question,voice_control
        control=voice_control(question or "")
        from jarvis_audio.speech import navigation_request
        explicit=navigation_request(question or "")
        if explicit:navigation={"step_action":explicit,"from_step":step_index,"basis":"user_request"}
        from .revisions import apply_revision
        try:
            revised=apply_revision(session,navigation.get("plan_revision"),step_index)
        except ValueError:
            revised=None
            reply="I couldn’t update those steps safely. Tell me which action needs changing."
            navigation={"step_action":"stay"}
        if revised:navigation={"step_action":"stay"}
        nav=_request_step_action(session,navigation,question or "",step_index)
        if nav.get("applied") and nav.get("instruction"):reply=nav["instruction"]
        if nav.get("reason")=="connection_needs_resolution":reply=nav["instruction"]
        if nav.get("step_action")=="next" and not (nav.get("ready") or nav.get("applied")):
            current=session.plan.steps[session.pipeline.step-1]
            from jarvis_vision.part_facts import reviewed_step_speech
            reply=reviewed_step_speech(current) if speech.announces_other_step(reply,session.pipeline.step) else reply
        from jarvis_vision.part_facts import guard_reply
        from .part_identity import part_question,guard_role_reply
        if speech.step_question(question or "") is None and not part_question(question):
            reply = guard_reply(reply, session.plan.steps[session.pipeline.step - 1], question=question)
        from .disputes import guard_disputed_reply
        if speech.step_question(question or "") is None and not part_question(question):
            reply = guard_disputed_reply(session,reply,question=question)
            from .placement_evidence import guard_placement_reply
            reply = guard_placement_reply(session,reply)
            from .step_scope import guard_step_scope
            reply = guard_step_scope(session.plan,session.pipeline.step,reply)
            reply = guard_role_reply(session,reply)
        if speech.announces_other_step(reply, session.pipeline.step):
            current = session.plan.steps[session.pipeline.step - 1]
            from jarvis_vision.part_facts import reviewed_step_speech
            reply = reviewed_step_speech(current)
        if control=="quiet":session.quiet_mode=True;reply="All right."
        elif control=="resume":session.quiet_mode=False;reply="Of course."
        elif session.quiet_mode and not asks_question(question or ""):reply=""
        allow_reply=bool(reply) and (not session.quiet_mode or asks_question(question or "") or control=="quiet")
        session.user_turn_until=0
        session.pipeline.request_check()
        before = len(session.events)
        t = session.now()
        if question:
            session.engine.history.append(("user", question))
            session.engine._emit([LoopEvent("user", t, step_index, question)], t)
        if reply:
            session.last_question={"step":session.pipeline.step,"at":t,"text":reply[-800:]} if "?" in reply else None
            session.engine.history.append(("jarvis", reply))
            if not (nav.get("applied") and reply.strip()==str(nav.get("instruction") or "").strip()):
                session.engine._emit([LoopEvent("advice", t, session.pipeline.step, reply,
                                              trigger="speech", source="conversation")], t)
        return jsonify({"events": session.unsent(before), "state": session.state(), "text": question or "", "allow_reply":allow_reply,"navigation":nav})


def _direct_guide_answer(session_id,text):
    from jarvis_audio.speech import step_question_reply
    from .part_identity import part_question_reply
    session=_find(session_id)
    if session is None:return _error("no such session",404)
    with session.lock:
        reply=step_question_reply(session.plan,text) or part_question_reply(session.plan,session.pipeline.step,text)
        if reply is None:return None
        session.conversation_turn+=1
        session.user_turn_until=0
        before=len(session.events);t=session.now()
        session.last_question={"step":session.pipeline.step,"at":t,"text":reply[-800:]} if "?" in reply else None
        session.engine.history.extend([("user",text),("jarvis",reply)])
        session.engine._emit([LoopEvent("user",t,session.pipeline.step,text),
            LoopEvent("advice",t,session.pipeline.step,reply,trigger="speech",source="conversation")],t)
        return jsonify({"state":session.state(),"events":session.unsent(before),"text":text,"allow_reply":True})


@loop_bp.post("/sessions/<session_id>/say")
def say(session_id: str):
    payload = request.get_json(silent=True)
    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text.strip():
        return _error('JSON body with a non-empty "text" is required', 400)
    text = text.strip()[:MAX_SPEECH_CHARS]
    from jarvis_audio.api import is_start_phrase
    if is_start_phrase(text):
        return begin_guidance(session_id)
    from jarvis_audio.speech import navigation_request
    explicit=navigation_request(text)
    if explicit:return _explicit_navigation_response(session_id,explicit,text)
    direct=_direct_guide_answer(session_id,text)
    if direct is not None:return direct
    if background_judging:
        answer = _converse(session_id, question=text)
        if answer is not None:
            return answer
    return _act(session_id, lambda session, t: session.engine.on_speech(text, t))


@loop_bp.post("/sessions/<session_id>/audio")
def audio(session_id: str):
    upload = request.files.get("audio")
    if upload is None:
        return _error('an "audio" recording upload is required', 400)
    data = upload.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        return _error("recording too large (12 MB max)", 413)
    if _find(session_id) is None:
        return _error("no such session (it may have expired); start again", 404)
    if request.args.get("stream") == "1" and data[:4] == b"RIFF":
        return _stream_converse(session_id, data)
    if background_judging and data[:4] == b"RIFF":
        answer = _converse(session_id, audio_data=data)
        if answer is not None:
            return answer
    try:
        text = transcribe(io.BytesIO(data)).strip()[:MAX_SPEECH_CHARS]
    except (RuntimeError, ImportError) as exc:
        return _error(f"could not transcribe: {exc}", 503)
    return _act(session_id, lambda session, t: session.engine.on_speech(text, t) if text else None,
                {"text": text})


@loop_bp.post("/sessions/<session_id>/confirm")
def confirm(session_id: str):
    return _explicit_navigation_response(session_id,"next")


@loop_bp.post("/sessions/<session_id>/interrupt")
def interrupt_conversation(session_id):
    session = _find(session_id)
    if session is None:
        return _error("no such session", 404)
    payload = request.get_json(silent=True) or {}
    try:
        turn = int(payload.get("turn", 0))
    except (TypeError, ValueError):
        return _error("turn must be a number", 400)
    with session.lock:
        if payload.get("release"):
            if turn==session.client_turn:
                session.user_turn_until=0
                session.pipeline.request_check()
            return jsonify({"ok":True})
        # A delayed interruption must never invalidate a newer audio upload.
        if turn > session.client_turn:
            session.client_turn = turn
            session.conversation_turn += 1
            session.user_turn_until=clock()+45
            session.pipeline._settle_id+=1
            partial = (session.pipeline.pending_completion is None and session.pipeline.completion_count > 0
                       and session.pipeline._completion_at is not None
                       and session.now() - session.pipeline._completion_at < 10)
            session.pipeline.cancel_pending(preserve_confirmation=partial)
    return jsonify({"ok": True})


def _stream_converse(session_id, data):
    import json
    import os
    from flask import Response, stream_with_context
    from jarvis_audio.speech import stream_audio_reply, check_audio, literal_transcript
    from jarvis_vision.gemini import GeminiRecognizer, GeminiError
    session = _find(session_id)
    if session is None:
        return _error("no such session", 404)
    try:
        check_audio(data, "audio/wav")
        client_turn = int(request.form.get("turn", 0))
        turn_frame = None
        upload = request.files.get("frame")
        if upload is not None:
            frame_data = upload.read(MAX_FRAME_BYTES + 1)
            if len(frame_data) > MAX_FRAME_BYTES:
                return _error("conversation frame too large (8 MB max)", 413)
            from jarvis_vision.preprocess import load_image
            turn_frame = load_image(frame_data)
    except (ValueError, TypeError) as exc:
        return _error(str(exc), 400)
    client = GeminiRecognizer(model=os.environ.get("JARVIS_CONVERSATION_MODEL"), retries=0)
    if not client.api_key:
        return _error("The conversation model needs a GEMINI_API_KEY.", 503)
    pretranscribed = None
    if not session.engine._started:
        from jarvis_audio.api import standby_transcript,is_start_phrase
        try:
            pretranscribed=standby_transcript(data)
        except (GeminiError,ValueError) as exc:
            return _error(str(exc),502)
        if is_start_phrase(pretranscribed):
            with session.lock:
                if client_turn < session.client_turn:
                    return _error("This speech turn was interrupted.",409)
                session.client_turn=client_turn
                if turn_frame is not None:
                    session.latest_frame=turn_frame.copy();session.latest_frame_at=clock()
                before=len(session.events)
                now=session.now()
                session.engine.history.append(("user",pretranscribed))
                session.engine._emit([LoopEvent("user",now,session.pipeline.step,pretranscribed)],now)
                if not session.engine._started:
                    session.pipeline._step_entered_at=now
                    session.engine.start(now)
                answer={"events":session.unsent(before),"state":session.state(),
                        "text":pretranscribed,"ignored":False}
            packets=[{"type":"transcript","text":pretranscribed},{"type":"done","answer":answer}]
            return Response("".join(json.dumps(packet)+"\n" for packet in packets),mimetype="application/x-ndjson")
        # Other speech is still a real user turn: answer preparation questions without
        # starting or advancing the build. Reuse this transcript instead of transcribing twice.
    with session.lock:
        if client_turn < session.client_turn:
            return _error("This speech turn was interrupted.", 409)
        session.client_turn=client_turn
        if turn_frame is not None:
            session.latest_frame = turn_frame.copy()
            session.latest_frame_at = clock()
        session.conversation_turn+=1
        session.user_turn_until=clock()+45
        turn = session.conversation_turn
        quiet_at_start=session.quiet_mode
        step_index = session.pipeline.step
        session.now()

    captured_step=step_index
    assistant_speech = request.form.get("assistant_speech","")[:1600]

    def lines():
        nonlocal turn,step_index
        heard, reply, ignored = "", [], False
        decided=False
        quiet_requested=quiet_at_start
        control_action=None
        nav={"step_action":"stay","ready":False,"from_step":step_index}
        block_navigation_speech=False
        review_response_sent=False
        started = time.perf_counter()
        first_sentence_ms = None
        source=None
        user_recorded=False
        # Flush headers before audio-only recognition; never fabricate a transcript from task context.
        yield json.dumps({"type": "ready"}) + "\n"
        try:
            literal=pretranscribed if pretranscribed is not None else literal_transcript(client,data)
            # The UI can show what was heard before visual reasoning and reply generation.
            with session.lock:
                transcript_current = turn == session.conversation_turn and client_turn >= session.client_turn
            if transcript_current and literal:
                yield json.dumps({"type":"transcript","text":literal})+"\n"
            with session.lock:
                stale=turn!=session.conversation_turn or client_turn<session.client_turn
                if not stale:
                    from .disputes import note_dispute
                    note_dispute(session,literal)
                    from .part_identity import note_role_correction
                    note_role_correction(session,literal)
                step_index,current_context,current_history,current_image=_conversation_snapshot(session, compact=True)
            if stale:
                yield json.dumps({"type":"interrupted"})+"\n"
                return
            from jarvis_audio.speech import step_question_reply
            from .part_identity import part_question_reply
            explanation=step_question_reply(session.plan,literal) or part_question_reply(session.plan,step_index,literal)
            if explanation is not None:
                source=iter([{"type":"relevance","decision":"relevant"},{"type":"transcript","text":literal},
                    {"type":"step_action","step_action":"stay"},{"type":"speech","text":explanation}])
            else:
                source=stream_audio_reply(client,data,current_context,current_history,current_image,
                    assistant_speech=assistant_speech,quiet_mode=quiet_at_start,verified_transcript=literal)
            for packet in source:
                with session.lock:
                    interrupted = (turn != session.conversation_turn or client_turn<session.client_turn
                        or session.pipeline.step!=(nav.get("to_step") if nav.get("applied") else step_index)
                        or _find(session_id) is not session)
                if interrupted:
                    yield json.dumps({"type": "interrupted"}) + "\n"
                    return
                if packet["type"] == "relevance":
                    decided=True
                    ignored = packet["decision"] == "background"
                    if not ignored:
                        with session.lock:
                            if client_turn < session.client_turn:
                                stale=True
                            else:
                                stale=False
                                turn = session.conversation_turn
                                session.client_turn = client_turn
                                if packet["decision"] == "interrupt" and session.pipeline.pending_completion is not None:
                                    session.pipeline.cancel_pending()
                        if stale:
                            yield json.dumps({"type":"interrupted"})+"\n"
                            return
                        if literal and not user_recorded:
                            with session.lock:
                                before_input=len(session.events)
                                t=session.now()
                                session.engine.history.append(("user",literal))
                                session.engine._emit([LoopEvent("user",t,step_index,literal)],t)
                                user_recorded=True
                                input_packet={"type":"progress","state":session.state(),"events":session.unsent(before_input)}
                            yield json.dumps(input_packet)+"\n"
                if packet["type"] == "control":
                    action=packet["action"]
                    control_action=action
                    with session.lock:
                        if action=="quiet":session.quiet_mode=True
                        elif action=="resume":session.quiet_mode=False;_apply_pace(session,action,session.now())
                        elif action=="pause":_apply_pace(session,action,session.now())
                        elif action in ("next","back"):
                            nav=_request_step_action(session,{"step_action":action,"from_step":captured_step,
                                "basis":"user_request"},heard,step_index)
                        quiet_requested=session.quiet_mode
                    if nav.get("reason") in ("connection_needs_resolution","waiting_for_start","already_finished") and not quiet_requested:
                        reply.append(nav["instruction"])
                        yield json.dumps({"type":"speech","text":nav["instruction"]})+"\n"
                    if action in ("next","back") and nav.get("applied"):
                        yield json.dumps({"type":"progress","state":session.state(),"events":[]})+"\n"
                    if action in ("next","back") and nav.get("applied") and nav.get("instruction") and not quiet_requested:
                        reply.append(nav["instruction"])
                        yield json.dumps({"type":"speech","text":nav["instruction"]})+"\n"
                if packet["type"]=="step_action":
                    from .revisions import apply_revision
                    with session.lock:
                        try:
                            revised=apply_revision(session,packet.get("plan_revision"),step_index)
                            revision_error=None
                        except ValueError as exc:
                            revised=None
                            revision_error=str(exc)
                        if revised or revision_error:packet={"step_action":"stay"}
                        if packet.get("basis") in ("user_confirmation","user_request"):
                            packet={**packet,"from_step":captured_step}
                        nav=_request_step_action(session,packet,heard,step_index)
                    if revised:
                        yield json.dumps({"type":"plan_revision",**revised,"state":session.state()})+"\n"
                    if revision_error:
                        yield json.dumps({"type":"error","error":revision_error})+"\n"
                        return
                    block_navigation_speech=packet.get("step_action") in ("next","back") and not (nav.get("ready") or nav.get("applied")) and nav.get("reason")!="already_finished"
                    if nav.get("reason") in ("connection_needs_resolution","waiting_for_start") and not quiet_requested:
                        reply.append(nav["instruction"])
                        yield json.dumps({"type":"speech","text":nav["instruction"]})+"\n"
                    packet={"type":"step_action",**nav}
                    # A model's speculative next action is not a reason to silence an ordinary question.
                    if nav.get("applied") and nav.get("instruction"):
                        yield json.dumps({"type":"progress","state":session.state(),"events":[]})+"\n"
                        if not quiet_requested:
                            reply.append(nav["instruction"])
                            yield json.dumps({"type":"speech","text":nav["instruction"]})+"\n"
                        block_navigation_speech=True
                    elif block_navigation_speech and nav.get("reason")=="current_step_not_verified":
                        block_navigation_speech=False
                if packet["type"] == "transcript":
                    heard = packet["text"]
                elif packet["type"] == "speech":
                    if block_navigation_speech:continue
                    from jarvis_audio.speech import asks_question, announces_other_step
                    from jarvis_vision.part_facts import guard_reply
                    with session.lock:
                        original_text=packet["text"]
                        before_guard=packet["text"]
                        guarded=guard_reply(before_guard, session.plan.steps[session.pipeline.step - 1], question=heard) if explanation is None else before_guard
                        if guarded!=before_guard:
                            if review_response_sent:continue
                            review_response_sent=True
                        packet = {**packet, "text": guarded}
                        from .disputes import guard_disputed_reply
                        packet = {**packet,"text":guard_disputed_reply(session,packet["text"],question=heard) if explanation is None else packet["text"]}
                        if explanation is None:
                            from .placement_evidence import guard_placement_reply
                            packet={**packet,"text":guard_placement_reply(session,packet["text"])}
                            from .step_scope import guard_step_scope
                            packet={**packet,"text":guard_step_scope(session.plan,session.pipeline.step,packet["text"])}
                            from .part_identity import guard_role_reply
                            packet={**packet,"text":guard_role_reply(session,packet["text"])}
                        current = session.plan.steps[session.pipeline.step - 1]
                        if announces_other_step(packet["text"], session.pipeline.step):
                            from jarvis_vision.part_facts import reviewed_step_speech
                            packet = {**packet, "text": reviewed_step_speech(current)}
                            block_navigation_speech = True
                        if packet["text"]!=original_text:block_navigation_speech=True
                    if quiet_requested and control_action not in ("quiet","resume","pause") and not asks_question(heard):
                        continue
                    if first_sentence_ms is None:
                        first_sentence_ms = round((time.perf_counter()-started)*1000)
                    reply.append(packet["text"])
                yield json.dumps(packet) + "\n"
            with session.lock:
                if (not ignored and turn != session.conversation_turn) or _find(session_id) is not session:
                    return
                before = len(session.events)
                t = session.now()
                if heard and not user_recorded:
                    session.engine.history.append(("user", heard))
                    session.engine._emit([LoopEvent("user", t, step_index, heard)], t)
                if reply:
                    text = " ".join(reply)
                    session.last_question={"step":session.pipeline.step,"at":t,"text":text[-800:]} if "?" in text else None
                    session.engine.history.append(("jarvis", text))
                    if not (nav.get("applied") and text.strip()==str(nav.get("instruction") or "").strip()):
                        session.engine._emit([LoopEvent("advice", t, session.pipeline.step, text,
                            trigger="speech", source="conversation",
                            timings_ms={"conversation": round((time.perf_counter()-started)*1000),
                                        "first_sentence": first_sentence_ms or 0})], t)
                answer = {"events": session.unsent(before), "state": session.state(), "text": heard, "ignored": ignored,"navigation":nav}
            yield json.dumps({"type": "done", "answer": answer}) + "\n"
        except (GeminiError, ValueError) as exc:
            message = exc.friendly() if isinstance(exc, GeminiError) else "The speech stream could not be read."
            yield json.dumps({"type": "error", "error": message}) + "\n"
        finally:
            if source is not None and hasattr(source,"close"):source.close()
            with session.lock:
                if client_turn==session.client_turn:
                    session.user_turn_until=0
                    session.pipeline.request_check()

    return Response(stream_with_context(lines()), mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"})


@loop_bp.post("/sessions/<session_id>/reference")
def reference_frame(session_id):
    session=_find(session_id)
    if session is None:return _error("no such session",404)
    upload=request.files.get("reference")
    if upload is None:return _error("reference image is required",400)
    data=upload.read(MAX_FRAME_BYTES+1)
    if len(data)>MAX_FRAME_BYTES:return _error("reference image is too large",413)
    try:
        from jarvis_vision.preprocess import load_image
        image=load_image(data)
        step=int(request.form.get("step",0))
    except (ValueError,TypeError) as exc:return _error(str(exc),400)
    with session.lock:
        if not (session.plan.meta.get("spatial_program") or session.plan.meta.get("reference_build")):
            return _error("this task has no computed spatial model",400)
        if step != session.pipeline.step:
            return jsonify({"ignored":True})
        reference = session.geometry_steps.get(step, {}).get("build") or session.plan.meta.get("reference_build") or {}
        if reference.get("illustrative"):
            session.pipeline.reference_image = None
            return jsonify({"ignored": True, "reason": "illustration_is_not_verification_evidence"})
        session.pipeline.reference_image=(step,image.copy())
        if session.pipeline.collector:session.pipeline.collector.invalidate()
        session.pipeline.request_check()
    return jsonify({"ok":True})


@loop_bp.post("/sessions/<session_id>/transition")
def prepare_transition(session_id):
    session=_find(session_id)
    if session is None:return _error("no such session",404)
    payload=request.get_json(silent=True) or {}
    with session.lock:
        t=session.now()
        ready=(not session.paused and payload.get("step")==session.pipeline.step
               and session.pipeline.begin_transition(t))
        return jsonify({"ready":ready,"state":session.state(),"events":[]})


@loop_bp.post("/sessions/<session_id>/advance")
def advance_after_speech(session_id):
    expected=(request.get_json(silent=True) or {}).get("step")
    def finish(session,t):
        if session.paused or (expected is not None and expected!=session.pipeline.step):return
        if not session.pipeline.begin_transition(t):return
        session.advance_requested=False
        session.engine.finish_transition(t)
    return _act(session_id,finish)


_geometry_executor = ThreadPoolExecutor(max_workers=2,thread_name_prefix="jarvis-geometry")
_geometry_cache = {}
_geometry_cache_lock = threading.Lock()


def _reference_state(session):
    if not session.engine._started:return {"status":"waiting_for_guidance"}
    step=session.pipeline.step
    entry=session.geometry_steps.get(step,{})
    status=entry.get("status","idle")
    ready={str(index):item["build"] for index,item in session.geometry_steps.items()
           if item.get("status")=="ready"}
    result={"status":"building" if status=="queued" else status,"phase":status,"step":step,
            "model":session.geometry_model,"reference_builds":ready,
            "ready_steps":sorted(int(index) for index in ready),"total_steps":len(session.plan.steps)}
    if status=="error":result["error"]=entry.get("error","Could not generate this step's animation.")
    if status=="ready":
        result["reference_build"]=entry["build"]
        # Select the cached step without replacing the instruction plan or its progress.
        session.plan.meta["reference_build"]=entry["build"]
    result.update(state=session.state(),events=[])
    return result


@loop_bp.get("/sessions/<session_id>/reference-model")
def reference_model_status(session_id):
    session=_find(session_id)
    if session is None:return _error("no such session",404)
    with session.lock:
        session.now()
        return jsonify(_reference_state(session))


@loop_bp.post("/sessions/<session_id>/reference-model")
def generate_reference_model(session_id):
    from jarvis_instructions.geometry_backend import make_geometry_backend
    session=_find(session_id)
    if session is None:return _error("no such session",404)
    with session.lock:
        if not session.engine._started:return jsonify({"status":"waiting_for_guidance"})
        if session.geometry_batch_running:
            if session.geometry_steps.get(session.pipeline.step,{}).get("status")=="error":
                session.geometry_steps[session.pipeline.step]={"status":"queued"}
            return jsonify(_reference_state(session)),202
    try:backend=make_geometry_backend()
    except (ValueError,RuntimeError) as exc:return _error(str(exc),503)
    with session.lock:
        if session.geometry_batch_running:return jsonify(_reference_state(session)),202
        session.geometry_model=backend.name
        # Queue every instruction once. Only an explicit retry requeues the current failed step.
        for step in session.plan.steps:
            if step.index not in session.geometry_steps:
                session.geometry_steps[step.index]={"status":"queued"}
        if session.geometry_steps[session.pipeline.step].get("status")=="error":
            session.geometry_steps[session.pipeline.step]={"status":"queued"}
        if any(item.get("status")=="queued" for item in session.geometry_steps.values()):
            session.geometry_batch_running=True
            _geometry_executor.submit(_build_all_references,session,backend)
        return jsonify(_reference_state(session)),202 if session.geometry_batch_running else 200


def _build_all_references(session,backend):
    """One bounded worker per session: active step first, then all remaining instructions."""
    try:
        while True:
            with session.lock:
                if _find(session.id) is not session:return
                queued=[step for step,item in session.geometry_steps.items() if item.get("status")=="queued"]
                if not queued:return
                current=session.pipeline.step
                # Each illustration must build on the previous end pose, even after a manual skip.
                requested=min(queued)
                session.geometry_steps[requested]={"status":"building"}
            _build_reference(session,backend,requested)
    finally:
        with session.lock:session.geometry_batch_running=False


def _build_reference(session,backend,requested_step):
    import hashlib,json,copy
    from jarvis_instructions.spatial import reference_for_step
    from jarvis_instructions.models import TaskInstructions
    try:
        with session.lock:
            if _find(session.id) is not session:return
            plan_version=session.plan.meta.get("live_plan_revision",0)
            original=TaskInstructions.from_dict(session.plan.to_dict())
            previous=copy.deepcopy(session.geometry_steps.get(requested_step-1,{}).get("build"))
        cache_plan=original.to_dict()
        cache_plan["meta"]={k:v for k,v in cache_plan.get("meta",{}).items()
            if k not in ("reference_build","geometry_source","spatial_program")}
        key=hashlib.sha256(json.dumps({"plan":cache_plan,"model":backend.name,"step":requested_step,
            "previous":previous,"mode":"per-step-sequence-v6-detailed"},sort_keys=True).encode()).hexdigest()
        with _geometry_cache_lock:build=copy.deepcopy(_geometry_cache.get(key))
        if build is None:
            generated=reference_for_step(original,backend,requested_step,previous_reference=previous)
            build=generated.meta["reference_build"]
            with _geometry_cache_lock:
                if len(_geometry_cache)>=64:_geometry_cache.pop(next(iter(_geometry_cache)))
                _geometry_cache[key]=copy.deepcopy(build)
        with session.lock:
            if _find(session.id) is not session:return
            if session.plan.meta.get("live_plan_revision",0)!=plan_version:return
            # Keep every result, even if the user has already moved to another step.
            session.geometry_steps[requested_step]={"status":"ready","build":build}
            if session.pipeline.step==requested_step:session.plan.meta["reference_build"]=build
    except Exception as exc:
        with session.lock:
            if session.plan.meta.get("live_plan_revision",0)!=locals().get("plan_version",0):return
            session.geometry_steps[requested_step]={"status":"error",
                "error":(str(exc) or "Could not generate this step's animation.")[:500]}


def _request_step_action(session,navigation,heard,expected_step):
    from jarvis_audio.speech import navigation_request
    from jarvis_vision.part_facts import reviewed_step_speech
    action=navigation.get("step_action","stay")
    current=session.pipeline.step
    result={"step_action":action,"from_step":current,"to_step":current,"ready":False}
    if action=="stay":return result
    if not session.engine._started:
        return {**result,"reason":"waiting_for_start","instruction":"Say Jarvis, let’s start when you want to begin the walkthrough."}
    proposed=navigation.get("from_step",expected_step)
    if proposed is None:proposed=expected_step
    if proposed!=current or expected_step!=current:
        return {**result,"reason":"stale_step"}
    from .turn_intent import semantic_progress
    semantic=semantic_progress(navigation,heard)
    direct=navigation_request(heard)==action or semantic is not None
    if action=="back":
        if not direct:return {**result,"reason":"back_requires_user_request"}
        session.paused=False
        session.pause_reason=None
        session.pipeline.step_back(session.now())
        session.engine.last_result=None;session.engine._spoken_mistake=None
        session.advance_requested=False
        if session.engine._started:
            event=session.engine._step_event(session.now())
            event.source="announced transition"
            session.engine._emit([event],session.now())
        return {**result,"to_step":session.pipeline.step,"applied":True,
                "instruction":reviewed_step_speech(session.plan.steps[session.pipeline.step-1])}
    if action!="next":return {**result,"step_action":"stay","reason":"invalid_action"}
    if session.pipeline.finished:return {**result,"step_action":"stay","reason":"already_finished",
        "instruction":"You’ve reached the end of this guide."}
    # An explicit user request/report is user-controlled navigation, not camera proof.
    # Review flags continue to block automatic visual completion in PlanPipeline.
    if session.paused and not direct:return {**result,"reason":"guidance_paused"}
    if direct:
        if session.paused and semantic and semantic["intent"]=="completion_report":
            return {**result,"reason":"guidance_paused"}
        session.paused=False
        session.pipeline.cancel_pending()
        session.engine.confirm_step(session.now())
    elif (session.pipeline.pending_completion is None
          or session.now()-session.pipeline.pending_completion.timestamp>25):
        session.pipeline.request_check()
        return {**result,"reason":"current_step_not_verified"}
    session.advance_requested=True
    ready=session.pipeline.begin_transition(session.now())
    instruction=session.pipeline.pending_speech
    if ready:
        session.engine.finish_transition(session.now())
        session.advance_requested=False
        session.pause_reason=None
    if ready:
        from jarvis_vision.part_facts import reviewed_step_speech
        instruction = session.engine.finished_text if session.pipeline.finished else reviewed_step_speech(session.plan.steps[session.pipeline.step - 1])
    if ready:
        source=semantic["basis"] if semantic else "user_request" if direct else "camera"
        session.last_progress={"step":current,"source":source,"evidence":semantic["evidence"] if semantic else heard if direct else "verified current view"}
        session.last_question=None
    return {**result,"ready":False,"applied":ready,"to_step":session.pipeline.step,
            "confirmation_source":session.last_progress["source"] if ready else None,
            "instruction":instruction if ready else "","final":session.pipeline.finished}


def _explicit_navigation_response(session_id,action,spoken_request=None):
    session=_find(session_id)
    if session is None:return _error("no such session",404)
    payload=request.get_json(silent=True) or {}
    with session.lock:
        before=len(session.events)
        expected=payload.get("from_step",session.pipeline.step)
        heard=spoken_request or ("next step" if action=="next" else "previous step")
        if spoken_request:
            session.engine.history.append(("user",heard))
            session.engine._emit([LoopEvent("user",session.now(),session.pipeline.step,heard)],session.now())
        nav=_request_step_action(session,{"step_action":action,"from_step":expected,
            "manual_confirmation":spoken_request is None},heard,expected)
        return jsonify({"navigation":nav,"state":session.state(),"events":session.unsent(before),"text":spoken_request or ""})


@loop_bp.post("/sessions/<session_id>/navigate")
def navigate_step(session_id):
    session=_find(session_id)
    if session is None:return _error("no such session",404)
    payload=request.get_json(silent=True) or {}
    with session.lock:
        before=len(session.events)
        action=payload.get("step_action","stay")
        heard={"next":"next step","back":"previous step"}.get(action,"")
        navigation=_request_step_action(session,payload,heard,payload.get("from_step"))
        return jsonify({"navigation":navigation,"state":session.state(),"events":session.unsent(before)})


@loop_bp.post("/sessions/<session_id>/pace")
def set_guidance_pace(session_id):
    payload=request.get_json(silent=True) or {}
    action=payload.get("action")
    if action=="next":return _explicit_navigation_response(session_id,"next")
    if action not in ("pause","resume","next"):return _error("action must be pause, resume or next",400)
    return _act(session_id,lambda session,t: _apply_pace(session,action,t,payload.get("reason","user")))


def _apply_pace(session,action,t,reason="user"):
    if action=="pause" and reason=="workspace" and session.paused:return
    session.paused=action=="pause"
    session.pause_reason=reason if session.paused else None
    session.advance_requested=False
    if action=="pause":
        session.pipeline.cancel_pending()
        session.pipeline._settle_id += 1
    else:
        session.pipeline._step_entered_at=t
        if action=="next":
            # An explicit next-step request is the user's confirmation, including after a long pause.
            session.pipeline.cancel_pending()
            session.engine.confirm_step(t)
        elif (session.pipeline.pending_completion is not None
              and t-session.pipeline.pending_completion.timestamp > 25):
            session.pipeline.cancel_pending()
        session.advance_requested=session.pipeline.pending_completion is not None
