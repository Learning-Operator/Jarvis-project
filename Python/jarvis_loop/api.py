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
    from jarvis_vision.audio_narration import transcribe_audio
    return transcribe_audio(recording)


# Replaceable (tests, another model) without touching the routes.
judge_factory: Callable[[], Any] = _make_judge
advisor_factory: Callable[[], Any] = _make_advisor
gate_factory: Callable[[], Any] = _make_gate
transcribe: Callable[[Any], str] = _transcribe
clock: Callable[[], float] = time.monotonic
background_judging = True    # model looks on a worker thread; False: inside the request (tests)
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="jarvis-judge")


class Session:
    def __init__(self, plan: TaskInstructions, judge: Any, advisor: Any, gate: Any, fast: Any = None) -> None:
        self.id = uuid.uuid4().hex
        self.plan = plan
        self.judge, self.advisor = judge, advisor
        self.events: List[Dict[str, Any]] = []
        self.delivered = 0          # events[:delivered] have been in an answer
        self.lock = threading.Lock()
        self.started = self.touched = clock()
        runner = None
        if background_judging:
            from .background import JudgeRunner
            runner = JudgeRunner(self._deliver, _executor)
            if hasattr(judge, "prepare"):       # the layout judge works out each step's checks ahead
                _executor.submit(judge.prepare, plan)
        # The scene watcher already keeps the model from looking at an unchanged view, so a change
        # right after a look is judged within a second instead of waiting out the usual 4 s.
        watching = getattr(fast, "crop_kind", None) == "scene"
        self.pipeline = PlanPipeline(plan, judge, gate=gate, fast=fast, runner=runner,
                                     min_interval=1.0 if watching else 4.0)
        self.engine = LoopEngine(self.pipeline, advisor, outputs=[self._record], intro=plan_intro(plan),
                                 finished_text="Task complete. Nice work!")

    def _deliver(self, job: Any, verdict: Any, error: Any) -> None:
        """A background model answer: back into the engine under the session lock."""
        with self.lock:
            self.engine.on_judgement(job, verdict, error, round(clock() - self.started, 2))

    def unsent(self, before: int) -> List[Dict[str, Any]]:
        """Events for an answer: those since ``before`` plus any background ones not yet sent."""
        fresh = self.events[min(before, self.delivered):]
        self.delivered = len(self.events)
        return fresh

    def _record(self, event: LoopEvent) -> None:
        self.events.append({"seq": len(self.events) + 1, **event.to_dict()})

    def now(self) -> float:
        self.touched = clock()
        return round(self.touched - self.started, 2)

    def state(self) -> Dict[str, Any]:
        last = self.pipeline.last_judgement
        return {
            "id": self.id, "title": self.plan.title, "step": self.pipeline.step,
            "total": len(self.plan.steps), "finished": self.pipeline.finished,
            "judge": getattr(self.judge, "name", "vision model"),
            "advisor": getattr(self.advisor, "name", None) if self.advisor is not None else None,
            "looks": self.pipeline.checks,
            "seen": last.seen if last is not None else "",
            "seen_status": last.status.value if last is not None else None,
            "fast": self.pipeline.fast is not None and getattr(self.pipeline.fast, "crop_kind", "board") == "board",
            "watch": getattr(self.pipeline.fast, "crop_kind", None) == "scene",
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
    session = Session(plan, judge, advisor, gate_factory(), fast)
    with session.lock:
        session.engine.start(0.0)
        _store(session)
        session.delivered = len(session.events)
        return jsonify({"id": session.id, "state": session.state(), "events": list(session.events)}), 201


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
        if look_now:
            session.pipeline.request_check()
        session.engine.on_frame(image, t)
        session.engine.tick(t)

    return _act(session_id, act)


@loop_bp.post("/sessions/<session_id>/say")
def say(session_id: str):
    payload = request.get_json(silent=True)
    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text.strip():
        return _error('JSON body with a non-empty "text" is required', 400)
    text = text.strip()[:MAX_SPEECH_CHARS]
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
    try:
        text = transcribe(io.BytesIO(data)).strip()[:MAX_SPEECH_CHARS]
    except RuntimeError as exc:
        return _error(f"could not transcribe: {exc}", 503)
    return _act(session_id, lambda session, t: session.engine.on_speech(text, t) if text else None,
                {"text": text})


@loop_bp.post("/sessions/<session_id>/confirm")
def confirm(session_id: str):
    return _act(session_id, lambda session, t: session.engine.confirm_step(t))
