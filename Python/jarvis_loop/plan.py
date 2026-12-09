"""Follow a plain-language plan (jarvis_instructions.TaskInstructions) with the camera.

A LEGO build spec says exactly which part goes where, so ``MonitorPipeline`` can check it
by measuring. A generated plan ("fold the paper in half") only says what the camera should
*see* when a step is done (``expected_result``). ``PlanPipeline`` therefore shows the photo
and the step to the vision model and asks which of four states it is in:

    done         the expected result is visible          -> the loop moves to the next step
    mistake      something specific is wrong              -> JARVIS says what and how to fix it
    in_progress  nothing wrong, just not finished         -> silence
    unclear      the photo cannot show it                 -> silence

    plan = load_plan("examples/instructions/paper_airplane.json")
    pipeline = PlanPipeline(plan, GeminiStepJudge(), gate=FrameGate())
    engine = LoopEngine(pipeline, advisor, outputs=[...], intro=plan_intro(plan))

It stands where ``MonitorPipeline`` stands, so the engine, advisors and outputs are unchanged.

Each check is one model call, so they are kept rare: only when the table has settled after
something moved (``gate``), and never more often than ``min_interval`` seconds.

This is the model's judgement of one photo, not a measurement. ``PlanPipeline.confirm`` lets
the user move on by hand when the model cannot see that a step is done.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

from jarvis_instructions.models import InstructionFormatError, TaskInstructions
from jarvis_vision.models import BuildSpec, Status, StepSpec, VerificationResult
from jarvis_vision.perception import _strip_fences

STATES = ("done", "mistake", "in_progress", "unclear")
PLAN_DOMAIN = "generic"


@dataclass
class PlanStep(StepSpec):
    """A plan step in the shape the loop expects, keeping what the camera should see."""

    title: str = ""
    expected_result: str = ""
    common_mistakes: List[str] = field(default_factory=list)
    reference: str = ""             # the assembly graph state after this step, when the plan has one
    spoken_instruction: str = ""


@dataclass
class StepJudgement(VerificationResult):
    """The vision model's view of one step, in the shape the loop expects from the verifier."""

    seen: str = ""                  # what the model says it sees
    problem: Optional[str] = None   # what is wrong (status INCORRECT)
    fix: Optional[str] = None       # the next thing to do about it
    method: str = "model judgement from one photo, not a measurement"
    say: Optional[str] = None       # a fix to speak as is (the board check's hole-level correction)
    correction: Optional[Dict[str, Any]] = None   # {part, pin, seen_at, should_be, say, box, confidence}
    source: Optional[str] = None    # who decided: "board check" or the judge's name
    timings_ms: Dict[str, float] = field(default_factory=dict)
    view_hint: Optional[str] = None
    verification_checks: List[Dict[str, Any]] = field(default_factory=list)
    transition_speech: Optional[str] = None
    step_action: str = "stay"
    direction_verified: bool = False
    placement_observation: Dict[str, Any] = field(default_factory=dict)
    observed: Dict[str, Dict[str, str]] = field(default_factory=dict)   # board check: item -> end -> hole

    def to_dict(self) -> Dict[str, Any]:
        out = {**super().to_dict(), "seen": self.seen, "problem": self.problem, "fix": self.fix,
               "method": self.method}
        if self.placement_observation:out["placement_observation"]=self.placement_observation
        if self.correction:
            out["correction"] = self.correction
        return out


class StepJudge(Protocol):
    def judge(self, frame: Any, plan: TaskInstructions, step: int) -> Dict[str, Any]:
        """{"state": one of STATES, "confidence": 0..1, "seen": str, "problem": str|None, "fix": str|None}"""
        ...


# ------------------------------------------------------------------ the plan

def load_plan(path: str) -> TaskInstructions:
    """Read a TaskInstructions JSON file (what jarvis_instructions prints or its API returns)."""
    return usable(TaskInstructions.from_dict(json.loads(Path(path).read_text(encoding="utf-8"))))


def usable(plan: TaskInstructions) -> TaskInstructions:
    """The plan, or ValueError if it is a request for clarification rather than steps to follow."""
    if plan.needs_clarification or not plan.steps:
        questions = " ".join(plan.clarifying_questions) or "it has no steps"
        raise ValueError(f"the request is too vague to plan. Answer these and ask again: {questions}")
    return plan


def build_from_plan(plan: TaskInstructions) -> BuildSpec:
    """The plan as a BuildSpec the loop can step through (no parts: there is nothing to measure)."""
    build_id = re.sub(r"[^a-z0-9]+", "_", plan.title.lower()).strip("_") or "task"
    steps: List[StepSpec] = [
        PlanStep(index=s.index, instruction=s.instruction, adds=[], title=s.title,
                 expected_result=s.expected_result, common_mistakes=list(s.common_mistakes),
                 reference=s.reference, spoken_instruction=s.spoken_instruction)
        for s in plan.steps
    ]
    return BuildSpec(build_id=build_id, name=plan.title, steps=steps, domain=PLAN_DOMAIN)


def plan_intro(plan: TaskInstructions) -> List[str]:
    """What the user should hear before step 1: the goal, what to get ready, and the hazards."""
    lines = [f"Task: {plan.title}. Goal: {plan.goal}"]
    if plan.materials:
        items = [f"{m.name} ({m.quantity})" if m.quantity else m.name for m in plan.materials]
        lines.append("You will need: " + ", ".join(items) + ".")
    lines += [f"Safety: {note}" for note in plan.safety_notes]
    lines += [f"I am assuming: {a}" for a in plan.assumptions]
    return lines


# ----------------------------------------------------------------- the judge

CROP_NOTE = ("The photo is a top-down crop of a breadboard around what just changed. Every hole is labelled"
             " with its name (rows a-j, columns by number; t+/t-/b+/b- are the power rails); holes circled"
             " in yellow are where the camera thinks the new legs or wire ends are. Use the labels for positions.")


SCENE_CROP_NOTE = ("The image has three panels. Left: the whole workspace now, with a yellow box around the area"
                   " that changed during this step. Middle: that area when the step started. Right: the same area"
                   " now, zoomed in. Compare the middle and right panels to see exactly what was added or moved,"
                   " and use the left panel to judge where it sits relative to everything else. If something is"
                   " in the wrong place, say where it is and where it should be (left, right, up, down as seen"
                   " in the image, and how far).")


def fold_direction(plan,step):
    current=next(s for s in plan.steps if s.index==step)
    text=current.instruction.lower()
    if not re.search(r"\bfold",text):return None
    if re.search(r"length\s*wise|lengthways|longitudinal|bring.*long edges.*together",text):return "original_long"
    if re.search(r"width\s*wise|widthways|crosswise|bring.*short edges.*together",text):return "original_short"
    return None


def judge_prompt(plan: TaskInstructions, step: int, crop: Any = False) -> str:
    """``crop``: False (the whole frame), True or "board" (the hole-labelled breadboard crop) or
    "scene" (the three-panel picture of what changed, from ``scene.SceneWatcher``)."""
    this = next(s for s in plan.steps if s.index == step)
    done = [f"{s.index}. {s.instruction}" for s in plan.steps if s.index < step]
    nxt = next((s for s in plan.steps if s.index == step + 1), None)
    lines = [
        "You are checking someone's progress on a hands-on task from one photo of their workspace.",
        *([SCENE_CROP_NOTE] if crop == "scene" else [CROP_NOTE] if crop else []),
        f"Task: {plan.title}",
        f"Goal: {plan.goal}",
        "Steps already finished:" if done else "No steps are finished yet.",
        *done,
        f"Current step {step} of {len(plan.steps)}: {this.instruction}",
        f"When this step is done correctly the camera should see: {this.expected_result}",
    ]
    if plan.meta.get("user_confirmed_facts"):
        lines.append("USER-CONFIRMED IDENTITY/ORIENTATION (override guessed module roles): " +
                     json.dumps(plan.meta["user_confirmed_facts"]))
    if this.common_mistakes:
        lines.append("Mistakes people often make at this step: " + "; ".join(this.common_mistakes))
    if this.reference:
        lines += ["Proposed reference for this step, computed from the build plan (may contain generated assumptions; actual photos and user-confirmed roles override it). Use visible evidence for positions,"
                  " orientation and which parts are attached or connected; the photo will not show coordinates.",
                  this.reference]
    if nxt:
        lines.append(f"The step after this one: {nxt.instruction}")
    lines += [
        "",
        "Look only at what is visible in the photo. Do not guess at anything hidden or out of frame.",
        "When a computed spatial reference is present, compare the actual work to its geometry, "
        "including relative positions, crease/hinge axes, attachment topology and orientation. "
        "Align object landmarks before translating model directions into camera directions. "
        "A rotated camera or rotated workpiece does not itself mean the task is wrong. "
        "Never invent a dimension or joint angle that the image cannot establish.",
        "Identify assembled modules using multiple visible landmarks, not black color alone. "
        "If identity or connector geometry cannot be distinguished, report unclear instead of "
        "claiming the user chose the wrong section. Rotation of a whole rigid assembly on the "
        "table is not a construction error unless a specified connection requires that alignment. "
        "Use image-left/image-right or named visible landmarks; do not infer the user's body "
        "position, their left/right, or clockwise rotations from an unknown viewing side.",
        "Choose the state of the CURRENT step:",
        "Break its expected_result into all required visual checks. Report each in checks as "
        "{feature, visible:boolean, satisfied:boolean, evidence:one concrete observation}. Include "
        "every required condition; do not list only easy checks. done requires ALL checks visible "
        "and satisfied, with specific evidence in the ACTUAL camera image. A partial action is "
        "in_progress even when one feature is correct. If the step says fold THEN unfold, a folded "
        "sheet is still in_progress. A target diagram never counts as completion evidence.",
        "Also output step_action: next ONLY for done, otherwise stay. A camera judgement never "
        "requests back; the user controls backtracking. "
        "For done, also provide transition_speech: a brief natural acknowledgement of the verified "
        "result followed by a conversational introduction to the next action listed above. Preserve "
        "the next action's geometric constraints. Do not read step numbers or quote the instructions "
        "verbatim. On the final step, briefly acknowledge completion without inventing another action.",
        '- "done": what the camera should see is clearly visible.',
        '- "mistake": something specific is visibly wrong and must be undone or corrected.',
        '- "in_progress": nothing is wrong, the step is simply not finished or not started.',
        '- "unclear": the photo cannot show it (blurry, blocked by a hand, out of frame, not visible from here).',
        "Not having done the step yet is in_progress, not a mistake.",
        "Correctly completed later steps are allowed. Never call an already attached later component "
        "a mistake merely because its scheduled step is in the future; require a visible physical conflict. "
        "An open cockpit, deliberate slot, or spacing between chassis rails is not an unengaged joint. "
        "Report a connector gap only if you can identify both mating surfaces and visible separation "
        "at that joint. Hidden engagement or occlusion means unclear, not a confident detach/reattach command.",
        "For an inspection action, judge only whether the specifically requested surfaces or "
        "features are visible. If they are clearly shown, that inspection is done; do not keep "
        "requiring a hidden fit, an attachment, or certainty about the next action. If the plan "
        "describes assembly instead, require the actual resulting connection. Materials lists "
        "and illustrative models are not additional completion requirements.",
        "When you clearly see an actual mistake, report mistake now; do not wait for the user "
        "to ask. Include a short, natural spoken fix: identify the visible issue and give one "
        "concrete action, normally under 30 words. Use calm language such as move that edge "
        "slightly left rather than scolding or generic warnings. Do not call ordinary unfinished "
        "work a mistake. Confidence must reflect the visual evidence.",
        "Advance when the visible result clearly meets the step; do not require a perfect demonstration "
        "or the exact camera angle implied by the wording. Hands holding the work are normal: only "
        "use unclear when they hide the features needed to judge it. Do not infer completion from "
        "resemblance to a later stage: verify the precise end state of the CURRENT step. "
        "Do not infer an invisible crease or connection just because the user claims it is complete.",
        "For paper folding, judge visible paper edges, shape and creases against earlier views. "
        "Visible paper alone does not prove a fold is complete. If a decisive crease, matching edge "
        "or required unfolding is not visible, use unclear or in_progress, never done. "
        "For unclear, include view_hint: one friendly, specific way to improve the view based on what IS visible. "
        "If a face fills the image, ask to tilt toward the desk. If paper is visible but the fold is hidden, "
        "ask to hold the folded edge toward the camera. Do not repeatedly say you cannot see the build.",
        "",
        'Reply with JSON only: {"state": "done" | "mistake" | "in_progress" | "unclear",',
        ' "step_action":"next|stay", "confidence": 0.0 to 1.0, "seen": "one sentence on what is visible",',
        ' "problem": "what is wrong, or null", "fix": "the single next thing to do to correct it, or null", "view_hint": "specific camera suggestion if unclear, otherwise null", "checks": [{"feature":"required feature","visible":true,"satisfied":true,"evidence":"actual observation"}], "transition_speech":"short natural acknowledgement and next action, only when done"}',
    ]
    return "\n".join(lines)


def parse_judgement(text: str) -> Dict[str, Any]:
    """The model's reply as a clean verdict. Raises ValueError if it is not usable JSON."""
    try:
        data = json.loads(_strip_fences(text or ""))
    except json.JSONDecodeError as exc:
        raise ValueError(f"the vision model did not return valid JSON ({exc.msg})") from None
    if not isinstance(data, dict):
        raise ValueError("the vision model did not return a JSON object")
    state = str(data.get("state") or "").strip().lower()
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    def clean(v: Any) -> Optional[str]:
        return str(v).strip() if v not in (None, "", "null") and str(v).strip() else None

    return {"state": state if state in STATES else "unclear", "confidence": confidence,
            "step_action":"next" if state=="done" and data.get("step_action","next")=="next" else "stay",
            "seen": clean(data.get("seen")) or "", "problem": clean(data.get("problem")),
            "fix": clean(data.get("fix")),
            **({"checks": data["checks"]} if isinstance(data.get("checks"),list) else {}),
            **({"transition_speech":clean(data.get("transition_speech"))} if clean(data.get("transition_speech")) else {}),
            **({"view_hint": clean(data.get("view_hint"))} if clean(data.get("view_hint")) else {})}


def encode_frame(frame: Any, max_side: int = 1024, quality: int = 85) -> Tuple[bytes, str]:
    """(image bytes, mime type) for the model: a camera frame becomes a JPEG no larger than ``max_side``."""
    if isinstance(frame, (bytes, bytearray, memoryview)):
        data = bytes(frame)
        return data, "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    import cv2

    from jarvis_vision.preprocess import load_image, resize_long_edge

    ok, buffer = cv2.imencode(".jpg", resize_long_edge(load_image(frame), max_side), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode the frame as a JPEG")
    return buffer.tobytes(), "image/jpeg"


class GeminiStepJudge:
    """Asks the main model (Gemini, or OpenAI when that is the configured provider) whether the
    photo shows the step done. Needs GEMINI_API_KEY or OPENAI_API_KEY."""

    def __init__(self, client: Any = None, model: Optional[str] = None, timeout: float = 30.0,
                 use_crop: bool = False) -> None:
        """``client``: a ``GeminiRecognizer`` or ``OpenAIClient`` (anything with
        ``ask_about_image(image, mime, prompt)``); by default the main model (``providers.make_client``).
        ``use_crop``: when the pipeline has a labelled crop of what changed, judge that instead of
        the whole frame. Raises RuntimeError if there is no API key."""
        if client is None:
            from .providers import make_client
            client = make_client(model, timeout=timeout)
        self.client = client
        self.use_crop = use_crop
        self.name = str(getattr(client, "model", None) or model or "gemini")
        self.last_usage: Dict[str, int] = {}    # tokens of the last call, when the service reports them

    def _ask(self, image: bytes, mime: str, prompt: str) -> str:
        from jarvis_vision.gemini import GeminiRecognizer, build_request, extract_text

        if isinstance(self.client, GeminiRecognizer) or not hasattr(self.client, "ask_about_image"):
            # the same request ask_about_image sends, kept raw to read the token counts
            raw = self.client._post(build_request(image, mime, prompt))
            meta = (raw.get("usageMetadata") or {}) if isinstance(raw, dict) else {}
            self.last_usage = {"input_tokens": int(meta.get("promptTokenCount") or 0),
                               "output_tokens": int(meta.get("candidatesTokenCount") or 0)}
            return extract_text(raw)
        text = self.client.ask_about_image(image, mime, prompt)
        self.last_usage = dict(getattr(self.client, "last_usage", None) or {})
        return text

    def judge_with_visual_context(self, frame, plan, step, previous=None, focus_box=None):
        import base64
        from jarvis_vision.visual_context import load_visual_context
        from jarvis_vision.gemini import GeminiRecognizer, extract_text
        from .camera_details import current_views,overview_observation
        previous_observation=getattr(self,"last_placement_observation",None)
        if not previous_observation or previous_observation[0]!=step:previous_observation=None
        from .placement_evidence import connection_for
        connection=connection_for(plan,step)
        camera_views=current_views(frame,focus_box,previous_observation[1] if previous_observation else None,
            include_details=bool(connection))
        images = load_visual_context(plan.meta)
        if previous is not None:
            before, before_mime = encode_frame(previous)
            images.append({"data": before, "mime": before_mime, "label": "EARLIER CAMERA VIEW: not current completion evidence"})
        images.extend(camera_views)
        prompt = judge_prompt(plan, step) + ("\nUse original workspace and target photos to check part identity "
            "and intended geometry. The written generated plan is a HYPOTHESIS, not ground truth when "
            "it contradicts the reference or actual part surfaces. A plate with studs is not a smooth "
            "tile. If the plan requires a different part family or an unseen invented attachment "
            "location, report unclear and explain the plan/reference disagreement. Do not demand "
            "a replacement part that was never in the original inventory. Do not certify a hidden connection.")
        from .placement_evidence import connection_for,observer_prompt,audit_placement
        connection=connection_for(plan,step)
        if not connection:return parse_judgement(self._ask_views(images,prompt))
        # Both requests run off the live loop; the observer never sees the plan or target.
        from concurrent.futures import ThreadPoolExecutor
        neutral_views=[view for view in load_visual_context(plan.meta)
            if "TARGET APPEARANCE" not in view["label"]]
        neutral_views.extend(camera_views)
        with ThreadPoolExecutor(max_workers=2,thread_name_prefix="jarvis-placement") as pool:
            observing=pool.submit(self._ask_views,neutral_views,observer_prompt(connection[2]))
            verdict=parse_judgement(self._ask_views(images,prompt))
            if verdict["state"] not in ("done","mistake","in_progress"):return verdict
            try:
                from jarvis_vision.photo_guide import object_json
                observation=overview_observation(object_json(observing.result()),camera_views)
                self.last_placement_observation=(step,observation)
            except Exception:
                observation={"objects":[],"joint":{},"seen":""}
        return audit_placement(verdict,observation,connection)

    def _ask_views(self,images,prompt):
        import base64
        from jarvis_vision.gemini import GeminiRecognizer,extract_text
        if isinstance(self.client,GeminiRecognizer):
            parts=[{"text":prompt}]
            for view in images:
                parts.extend([{"text":view["label"]},{"inline_data":{"mime_type":view["mime"],
                    "data":base64.b64encode(view["data"]).decode("ascii")}}])
            return extract_text(self.client._post({"contents":[{"role":"user","parts":parts}],
                "generationConfig":{"temperature":0.1,"responseMimeType":"application/json"}}))
        labels="\n".join(f"Image {i+1}: {view['label']}" for i,view in enumerate(images))
        pairs=[(view["data"],view["mime"]) for view in images]
        if hasattr(self.client,"ask_about_images"):return self.client.ask_about_images(pairs,prompt+"\n"+labels)
        if hasattr(self.client,"complete_with_images"):return self.client.complete_with_images(prompt+"\n"+labels,pairs)
        return '{"state":"unclear","objects":[],"joint":{}}'

    def judge(self, frame: Any, plan: TaskInstructions, step: int, crop: Any = False) -> Dict[str, Any]:
        """``crop``: the frame is a crop of what changed, not the whole workspace (see ``judge_prompt``)."""
        image, mime = encode_frame(frame,max_side=1920,quality=94)
        return parse_judgement(self._ask(image, mime, judge_prompt(plan, step, crop)))

    def judge_against_reference(self, expected, frame, plan, step, previous=None):
        import base64
        from jarvis_vision.gemini import GeminiRecognizer,build_request,extract_text
        target,target_mime=encode_frame(expected)
        current,mime=encode_frame(frame)
        prompt=judge_prompt(plan,step)+("\nImages are explicitly labelled: the IDEALIZED TARGET is generated "
            "as an ILLUSTRATIVE, unmeasured guide which may contain errors; the written instruction is "
            "authoritative if it conflicts with the diagram. The final image is the ACTUAL CURRENT "
            "CAMERA view. An optional earlier camera image shows changes. The diagram is NOT "
            "evidence that the user has completed anything. Judge only features visible in the "
            "actual camera. Match landmarks/topology despite viewpoint differences; do not compare "
            "screen coordinates, diagram colors or absolute pixel sizes. If a required feature is "
            "hidden in the actual view, be uncertain about that feature instead of copying the reference.")
        if isinstance(self.client,GeminiRecognizer):
            body=build_request(current,mime,prompt)
            body["contents"][0]["parts"][1:1]=[
                {"text":"IDEALIZED TARGET (not a camera observation)"},
                {"inline_data":{"mime_type":target_mime,"data":base64.b64encode(target).decode("ascii")}},
                {"text":"ACTUAL CURRENT CAMERA OBSERVATION"}]
            if previous is not None:
                before,before_mime=encode_frame(previous)
                body["contents"][0]["parts"][3:3]=[
                    {"text":"EARLIER CAMERA OBSERVATION (not the target)"},
                    {"inline_data":{"mime_type":before_mime,"data":base64.b64encode(before).decode("ascii")}}]
            raw=self.client._post(body)
            return parse_judgement(extract_text(raw))
        if hasattr(self.client,"ask_about_images"):
            return parse_judgement(self.client.ask_about_images([(target,target_mime),(current,mime)],prompt))
        return self.judge(frame,plan,step)

    def audit_fold_direction(self,baseline,frame,required,verdict):
        """Classify the observed axis independently of the requested axis/target diagram."""
        import base64
        from jarvis_vision.gemini import GeminiRecognizer,build_request,extract_text
        prompt=("Independently inspect the paper fold in the actual camera images. FIRST is the "
            "beginning-of-step view, SECOND is now. The first image may already be folded; do not "
            "assume it is an unfolded rectangle. Identify the ORIGINAL sheet's long and short edge "
            "identities using visible landmarks and changes between images. Classify the CURRENT "
            "crease as parallel to the original long axis, original short axis, other, or unknown. "
            "A lengthwise crease brings the two original LONG edges together; a widthwise crease "
            "brings SHORT edges together. Screen vertical/horizontal, generic folded appearance, "
            "or the final rectangle's long edge alone cannot establish this. If the original edge "
            "identities or crease are hidden or ambiguous, return unknown. No desired answer is supplied. "
            "Return JSON only: {axis:original_long|original_short|other|unknown, "
            "edge_identity_visible:boolean,crease_visible:boolean,evidence:string,confidence:number}.")
        image,mime=encode_frame(frame);first,first_mime=encode_frame(baseline)
        if isinstance(self.client,GeminiRecognizer):
            body=build_request(image,mime,prompt)
            body["contents"][0]["parts"][1:1]=[{"text":"FIRST: beginning of step"},
                {"inline_data":{"mime_type":first_mime,"data":base64.b64encode(first).decode("ascii")}},
                {"text":"SECOND: current camera observation"}]
            raw=extract_text(self.client._post(body))
        elif hasattr(self.client,"ask_about_images"):
            raw=self.client.ask_about_images([(first,first_mime),(image,mime)],prompt)
        else:
            raw='{}'
        audit=json.loads(_strip_fences(raw))
        if not isinstance(audit,dict):raise ValueError("Fold direction audit must be a JSON object")
        visible=(audit.get("edge_identity_visible") is True and audit.get("crease_visible") is True
                 and bool(str(audit.get("evidence") or "").strip()))
        confidence=float(audit.get("confidence") or 0)
        observed=audit.get("axis")
        verified=visible and confidence>=.92 and observed==required
        verdict={**verdict,"direction_verified":verified,
            "checks":[*(verdict.get("checks") or []),{"feature":"fold direction against original sheet axes",
                "visible":visible,"satisfied":verified,"evidence":audit.get("evidence") or "Original edge identities not established."}]}
        if verified:return verdict
        verdict["transition_speech"]=None
        if visible and confidence>=.85 and observed in ("original_long","original_short") and observed!=required:
            lengthwise=required=="original_long"
            verdict.update(state="mistake",confidence=confidence,
                problem="The crease runs across the wrong original sheet axis.",
                fix=("Unfold that crease. Bring the two long edges together, keeping the crease parallel to the original long side."
                     if lengthwise else "Unfold that crease. Bring the two short edges together, keeping the crease parallel to the original short side."))
        else:
            verdict.update(state="unclear",view_hint="Show the whole sheet and its crease so I can check which original edges came together.")
        return verdict

    def judge_sequence(self, previous: Any, frame: Any, plan: TaskInstructions, step: int) -> Dict[str, Any]:
        """Compare a previous selected view with the current clear view in one model call."""
        import base64
        from jarvis_vision.gemini import GeminiRecognizer, build_request, extract_text
        before, before_mime = encode_frame(previous)
        image, mime = encode_frame(frame)
        prompt = (judge_prompt(plan, step) + "\nTwo views are provided in chronological order. "
                  "The FIRST view is earlier; the SECOND is the current state. Explain visible changes "
                  "in seen, and judge the CURRENT state only. Only a hand hiding the relevant features makes the task unclear. "
                  "If nothing relevant changed, do not invent a correction.")
        if isinstance(self.client, GeminiRecognizer):
            body = build_request(image, mime, prompt)
            body["contents"][0]["parts"][1:1] = [
                {"text": "FIRST: earlier selected view"},
                {"inline_data": {"mime_type": before_mime, "data": base64.b64encode(before).decode("ascii")}},
                {"text": "SECOND: current selected view"}]
            raw = self.client._post(body)
            usage = raw.get("usageMetadata") or {}
            self.last_usage = {"input_tokens": int(usage.get("promptTokenCount") or 0),
                               "output_tokens": int(usage.get("candidatesTokenCount") or 0)}
            return parse_judgement(extract_text(raw))
        if hasattr(self.client, "ask_about_images"):
            text = self.client.ask_about_images([(before, before_mime), (image, mime)], prompt)
            self.last_usage = dict(getattr(self.client, "last_usage", {}) or {})
            return parse_judgement(text)
        return self.judge(frame, plan, step)


# -------------------------------------------------------------- the pipeline

class PlanPipeline:
    """Stands in for ``MonitorPipeline`` when the task is a TaskInstructions plan.

    ``gate``: optional ``preprocess.FrameGate``. With it, a frame is judged once each time the
    table settles; give the gate here, not to the engine, so a settled frame that arrives
    inside ``min_interval`` is judged as soon as the interval is over instead of being lost.
    Without a gate every frame is a candidate, limited only by ``min_interval``.

    ``min_confidence``: judgements the model is less sure of than this are treated as unclear.

    ``fast``: optional ``fastcheck.FastChecker`` (breadboard plans with a mapped board). On every
    settle it compares the board with the last look and the step's planned holes in a few ms. A
    confident verdict is published at once, with a spoken ``say`` for mistakes; a change it cannot
    explain goes to the model judge as before (on the labelled crop when the judge has ``use_crop``).
    When nothing changed on the board, the model is not asked. ``min_interval`` limits model calls only.
    ``fast`` may also be a ``scene.SceneWatcher`` (any task, no board): it never decides, but the model
    is asked only when the view changed, always sees the three-panel picture of what changed, and a
    mistake carries ``correction.box`` (where on the frame the change is).

    ``runner``: optional ``background.JudgeRunner``. With it, model calls never block ``process``:
    the job runs on a worker and its answer comes back through ``LoopEngine.on_judgement`` (which
    calls ``accept``). The model then also checks the board check's verdicts after the fact
    (``confirm_with_model``) and can overrule a fast "mistake" when it is at least
    ``overrule_confidence`` sure the step is done.
    """

    def __init__(self, plan: TaskInstructions, judge: StepJudge, gate: Any = None,
                 min_interval: float = 4.0, min_confidence: float = 0.6, start_step: int = 1,
                 fast: Any = None, runner: Any = None, confirm_with_model: bool = True,
                 overrule_confidence: float = 0.8, clock: Any = time.perf_counter, collector: Any = None,
                 defer_advance: bool = False, completion_confirmations: int = 1) -> None:
        self.plan = usable(plan)
        self.build = build_from_plan(plan)
        self.judge = judge
        self.gate = gate
        self.collector = collector
        self.reference_image = None
        self._step_baseline = None
        self.geometry_building = False
        self.min_interval = min_interval
        self.min_confidence = min_confidence
        self.step = start_step
        self.finished = False
        self.defer_advance = defer_advance
        self.completion_confirmations = completion_confirmations
        self.completion_count = 0
        self._completion_at = None
        self._step_entered_at = 0.0
        self.pending_completion = None
        self.pending_speech = ""
        self._transition_step = None
        self._transition_started_at = None
        self.fast = fast
        self.runner = runner
        self.confirm_with_model = confirm_with_model
        self.overrule_confidence = overrule_confidence
        self.clock = clock
        self.last_judgement: Optional[StepJudgement] = None  # the latest one, including unclear ones
        self.last_fast: Any = None                  # the board check's latest outcome
        self.last_confirmation: Optional[Dict[str, Any]] = None   # the model's view of the last fast verdict
        self._wanted = gate is None     # a settled frame is waiting to be judged
        self._last_check: Optional[float] = None
        self._last_status: Optional[Status] = None
        self._last_problem: Optional[str] = None
        self._forced = False
        self._settle_id = 0
        self._last_fast_settle = -1     # settle of the latest published fast verdict
        self._pending = False           # a "judge" job is out
        self._confirm_pending = False
        self._look_box: Optional[List[int]] = None   # where the change was when the model was last asked
        self._held: Tuple[Any, Any] = (None, None)    # (crop, box) of the settle still waiting for a look
        self.checks = 0                 # how many times the judge has been asked
        self.fast_checks = 0            # how many board checks gave a verdict

    def request_check(self) -> None:
        """Judge the next frame whatever the gate and the interval say (the user asked JARVIS to look)."""
        self._forced = True

    def process(self, frame: Any, timestamp: float) -> Optional[StepJudgement]:
        """Judge the frame if it is time to. Returns a judgement only when there is news:
        the step is done, a mistake is seen, or the state changed."""
        if self.finished or self.pending_completion is not None:
            return None
        if self.collector is not None:
            ready = (not self._pending and (self._forced or self._last_check is None
                     or timestamp - self._last_check >= self.min_interval))
            candidate = self.collector.select(frame, timestamp, self.step, allow_select=ready)
            if candidate is None:
                return None
            frame = candidate
            self._wanted = True
            self._settle_id += 1
        settled = False
        if self.gate is not None:
            if self.gate.update(frame):
                self._wanted = settled = True
            elif self.gate.last_motion > self.gate.motion_threshold:
                self._wanted = False    # things are moving again: wait for the next settle
                self._held = (None, None)
        if settled or (self._forced and not self._pending) or (self.gate is not None and self.gate.last_motion > self.gate.motion_threshold):
            self._settle_id += 1
        if self._step_baseline is None:
            self._step_baseline=frame.copy() if hasattr(frame,"copy") else frame
        started = self.clock()
        crop, fast_timings, box = None, {}, None
        if self.fast is not None and (settled or self._forced or self.gate is None):
            out = self.fast.check(frame, self.step, self.clock)
            self.last_fast, fast_timings = out, dict(out.timings_ms)
            if out.decision is not None and out.confidence >= self.min_confidence:
                self._forced = False
                self._wanted = self.gate is None
                self.fast_checks += 1
                self._last_fast_settle = self._settle_id
                step = self.step
                published = self._publish(self._fast_result(out, timestamp, started))
                if published is not None and out.decision in ("mistake", "done"):
                    self._confirm(frame, out, step, timestamp, started, published.status)
                return published
            if out.nothing_changed and not self._forced:
                self._wanted = self.gate is None
                return None
            if out.change is not None:
                crop = out.change.crop
                box = getattr(out.change, "box", None)
            self._held = (crop, box)
        elif self._wanted:
            crop, box = self._held      # a settle that waited out min_interval keeps what it found
        if self._pending:
            return None
        if not self._forced:
            if not self._wanted:
                return None
            if self._last_check is not None and timestamp - self._last_check < self.min_interval:
                return None
            if self._pending:
                return None             # the model is still looking at an earlier settle
        self._forced = False
        self._wanted = self.gate is None
        self._last_check = timestamp
        self.checks += 1
        self._look_box = box if crop is not None else None
        self._held = (None, None)
        look = self._look(frame, crop, self.step)
        if self.runner is not None:
            from .background import Job

            self._pending = True
            self.runner.submit(Job("judge", self.step, self._settle_id, timestamp, started, look))
            return None
        t0 = self.clock()
        result = self._to_result(look(), timestamp)
        result.timings_ms = {**fast_timings, "model": _ms(self.clock() - t0)}
        return self._publish(result)

    def _look(self, frame: Any, crop: Any, step: int) -> Any:
        """The model call to make, as a function of nothing (so it can run on another thread)."""
        judge, plan = self.judge, self.plan
        if self.defer_advance and self.completion_count:
            recheck = ("\nINDEPENDENT COMPLETION RECHECK: An earlier frame suggested completion, but "
                "that is an untrusted candidate, not an established fact. Actively look for missing "
                "conditions, intermediate states, obscured edges and inconsistent geometry. "
                "Re-evaluate every required visual check from the CURRENT actual camera image. "
                "Do not copy an earlier verdict or use the target diagram as evidence.")
            plan=replace(plan,steps=[replace(s,reference=s.reference+recheck) if s.index==step else s
                                     for s in plan.steps])
        if plan.meta.get("visual_context") and hasattr(judge, "judge_with_visual_context"):
            previous = self.collector.previous if self.collector is not None else None
            import inspect
            if "focus_box" in inspect.signature(judge.judge_with_visual_context).parameters:
                focus=self._look_box
                look=lambda:judge.judge_with_visual_context(frame,plan,step,previous=previous,focus_box=focus)
            else:
                look = lambda: judge.judge_with_visual_context(frame, plan, step, previous=previous)
        elif (self.reference_image and self.reference_image[0] == step
                and not plan.meta.get("reference_build", {}).get("illustrative")
                and hasattr(judge,"judge_against_reference")):
            expected = self.reference_image[1].copy()
            previous = self.collector.previous.copy() if self.collector is not None and self.collector.previous is not None else None
            look = lambda: judge.judge_against_reference(expected,frame,plan,step,previous=previous)
        elif crop is not None and getattr(self.fast,"crop_kind",None)=="scene" and _takes_crop(judge):
            look=lambda: judge.judge(crop,plan,step,crop="scene")
        elif self.collector is not None and self.collector.previous is not None and hasattr(judge, "judge_sequence"):
            previous = self.collector.previous.copy()
            look = lambda: judge.judge_sequence(previous, frame, plan, step)
        elif crop is not None and getattr(judge, "use_crop", False):
            look = lambda: judge.judge(crop, plan, step, crop=True)
        else:
            look = lambda: judge.judge(frame, plan, step)
        required=fold_direction(plan,step)
        baseline=self._step_baseline
        def checked():
            verdict=look()
            if required and verdict.get("state")=="done" and hasattr(judge,"audit_fold_direction"):
                if baseline is None or not hasattr(judge,"audit_fold_direction"):
                    return {**verdict,"state":"unclear","direction_verified":False,
                        "view_hint":"Show the original edges and crease so I can check the fold direction."}
                return judge.audit_fold_direction(baseline,frame,required,verdict)
            return verdict
        return checked

    def _confirm(self, frame: Any, out: Any, step: int, timestamp: float, started: float, status: Status) -> None:
        """Let the model check a board-check verdict after it was already spoken (background only)."""
        if self.runner is None or not self.confirm_with_model or self._confirm_pending:
            return
        from .background import Job

        crop = out.change.crop if out.change is not None else None
        self._confirm_pending = True
        self.runner.submit(Job("confirm", step, self._settle_id, timestamp, started,
                               self._look(frame, crop, step), fast_status=status.value))

    def accept(self, job: Any, verdict: Optional[Dict[str, Any]], timestamp: float) -> Optional[StepJudgement]:
        """A model answer that ran in the background. Returns a judgement when it is news."""
        if job.kind == "judge":
            self._pending = False
        else:
            self._confirm_pending = False
        if verdict is None:
            if self.collector is not None:
                self.collector.invalidate()
            return None
        if self.finished or job.step != self.step or job.settle_id < self._settle_id:
            return None
        if job.kind == "confirm":
            agrees = {"incorrect": "mistake", "correct": "done"}.get(job.fast_status) == verdict.get("state")
            self.last_confirmation = {"step": job.step, "fast": job.fast_status, "model": verdict.get("state"),
                                      "confidence": verdict.get("confidence"), "agrees": agrees,
                                      "seen": verdict.get("seen"), "model_ms": job.model_ms}
            overrule = (job.fast_status == Status.INCORRECT.value and verdict.get("state") == "done"
                        and float(verdict.get("confidence") or 0) >= self.overrule_confidence)
            if not overrule or self.finished or job.step != self.step:
                return None
            result = self._to_result(verdict, timestamp)
            result.method = "model overruled the board check"
        else:
            if self.finished or job.step != self.step or job.settle_id < self._last_fast_settle:
                return None             # stale: the step moved on, or the board check answered a later settle
            result = self._to_result(verdict, timestamp)
        result.timings_ms = {"model": job.model_ms, "settle_to_answer": _ms(self.clock() - job.settled_at)}
        return self._publish(result)

    def confirm(self, timestamp: float) -> Optional[StepJudgement]:
        """The user says the step is done: move on without asking the model."""
        if self.finished or self.pending_completion is not None:
            return None
        return self._publish(StepJudgement(
            build_id=self.build.build_id, step=self.step, status=Status.CORRECT, confidence=1.0,
            timestamp=timestamp, domain=PLAN_DOMAIN, seen="You said this step is done.", method="confirmed by the user"))

    def _fast_result(self, out: Any, timestamp: float, started: float) -> StepJudgement:
        status = {"done": Status.CORRECT, "mistake": Status.INCORRECT}.get(out.decision, Status.IN_PROGRESS)
        correction = out.correction if status == Status.INCORRECT else None
        say = correction["say"] if correction else None
        result = StepJudgement(
            build_id=self.build.build_id, step=self.step, status=status, confidence=out.confidence,
            timestamp=timestamp, domain=PLAN_DOMAIN, seen=out.seen or out.reason,
            problem=out.problem if correction else None, fix=say,
            method="board check: changed holes compared with the plan's nets", say=say,
            correction=correction, source="board check", observed=dict(out.observed))
        result.timings_ms = {**out.timings_ms, "settle_to_verdict": _ms(self.clock() - started)}
        return result

    def _to_result(self, verdict: Dict[str, Any], timestamp: float) -> StepJudgement:
        state, confidence = verdict.get("state"), float(verdict.get("confidence") or 0.0)
        status = {"done": Status.CORRECT, "mistake": Status.INCORRECT,
                  "in_progress": Status.IN_PROGRESS}.get(state, Status.UNCERTAIN)
        reason = verdict.get("evidence_reason")
        if status == Status.UNCERTAIN and reason is None:
            reason = "cannot_tell_from_the_photo"
        elif status != Status.IN_PROGRESS and confidence < self.min_confidence:
            status, reason = Status.UNCERTAIN, "low_confidence_judgement"
        from jarvis_vision.part_facts import identity_conflicts, step_sources
        bound_step = self.plan.steps[self.step - 1]
        identity_problem = identity_conflicts(" ".join(str(verdict.get(key) or "") for key in ("seen", "problem", "fix")), step_sources(bound_step))
        if identity_problem:
            status, reason = Status.UNCERTAIN, "part_identity_disagreement"
            verdict = {**verdict, "view_hint":"I need to compare the piece surface with the original parts photo before suggesting a replacement."}
        result = StepJudgement(
            build_id=self.build.build_id, step=self.step, status=status, confidence=confidence,
            timestamp=timestamp, reason=reason, domain=PLAN_DOMAIN, seen=verdict.get("seen") or "",
            problem=verdict.get("problem") if status == Status.INCORRECT else None,
            fix=verdict.get("fix") if status == Status.INCORRECT else None,
            view_hint=(verdict.get("view_hint") or verdict.get("fix")) if status == Status.UNCERTAIN else None,
            verification_checks=verdict.get("checks") if isinstance(verdict.get("checks"),list) else [],
            step_action=verdict.get("step_action","next" if state=="done" else "stay"),
            placement_observation=verdict.get("placement_observation") or {},
            direction_verified=verdict.get("direction_verified") is True,
            transition_speech=verdict.get("transition_speech"),
            source=str(getattr(self.judge, "name", "") or "") or None)
        if status == Status.INCORRECT and self._look_box is not None:
            say = " ".join(t.rstrip(".") + "." for t in (result.problem, result.fix) if t) or None
            result.correction = {"part": None, "pin": None, "seen_at": None, "should_be": None, "say": say,
                                 "box": list(self._look_box), "confidence": confidence}
        return result

    def _publish(self, result: StepJudgement) -> Optional[StepJudgement]:
        if (getattr(self,"disputed_step",None)==self.step and result.status==Status.INCORRECT
                and not str(result.method).startswith("board check:")):
            result.status,result.reason=Status.UNCERTAIN,"disputed_visual_fit"
            result.fix=result.problem=result.correction=None
            result.view_hint=None
        from jarvis_vision.part_facts import step_needs_review
        if result.method != "confirmed by the user" and step_needs_review(self.plan.steps[self.step - 1]):
            result.status, result.reason = Status.UNCERTAIN, "plan_step_needs_review"
            result.fix = result.problem = result.correction = None
            result.view_hint = None
            self.last_judgement = result
            self.completion_count = 0
            return None
        if (result.status==Status.CORRECT and result.method!="confirmed by the user"
                and not str(result.method).startswith("board check:") and result.step_action!="next"):
            result.status,result.reason=Status.UNCERTAIN,"model_requested_stay"
            self.request_check()
        previous = self.last_judgement
        if self.defer_advance and result.status == Status.CORRECT:
            manual = result.method == "confirmed by the user"
            measured = str(result.method).startswith("board check:")
            if not manual and not measured:
                checks = result.verification_checks
                grounded = bool(checks) and all(isinstance(c,dict) and c.get("visible") is True
                    and c.get("satisfied") is True and isinstance(c.get("evidence"),str)
                    and c["evidence"].strip() for c in checks)
                directional=fold_direction(self.plan,result.step)
                from .step_scope import setup_step
                setup=setup_step(self.plan.steps[result.step-1])
                required_confidence=.8 if setup else .92
                if not grounded or result.confidence < required_confidence or (directional and not result.direction_verified):
                    self.completion_count = 0
                    self._completion_at = None
                    result.status, result.reason = Status.UNCERTAIN, "completion_not_visually_proven"
                else:
                    if self._completion_at is None or result.timestamp-self._completion_at >= 1.5:
                        self.completion_count += 1
                        self._completion_at = result.timestamp
                    if self.completion_count < (1 if setup else self.completion_confirmations) or result.timestamp-self._step_entered_at < (1.5 if setup else 5):
                        result.status, result.reason = Status.UNCERTAIN, "confirming_completion_in_another_view"
                if result.status == Status.UNCERTAIN and self.collector is not None:
                    self.collector.invalidate()  # an unchanged view still needs its independent second check
        elif result.status != Status.CORRECT:
            self.completion_count = 0
            self._completion_at = None
        self.last_judgement = result
        if result.status == Status.UNCERTAIN:
            return None
        # Plain progress is reported once. A mistake seen again after the table settled is news
        # (the user changed something and it is still wrong); without a gate, only a different one is.
        if result.status == self._last_status:
            confidence_upgraded = previous is not None and previous.confidence < 0.8 <= result.confidence
            repeat_is_news = (self.gate is not None or result.problem != self._last_problem
                              or confidence_upgraded or (previous is not None and result.fix != previous.fix))
            if result.status != Status.INCORRECT or not repeat_is_news:
                return None
        self._last_status, self._last_problem = result.status, result.problem
        if result.status == Status.CORRECT:
            if result.method!="confirmed by the user" and not str(result.method).startswith("board check:") and result.step_action!="next":
                return None
            if self.defer_advance:
                self.pending_completion = result
            else:
                self._advance(result,result.timestamp)

        return result

    def _advance(self,result,timestamp):
        self._last_status = None
        if self.fast is not None:
            self.fast.step_done(result.step,result.observed)
        if self.step >= len(self.build.steps):self.finished = True
        else:self.step += 1
        self.completion_count = 0
        self._completion_at = None
        self._step_entered_at = timestamp
        self._step_baseline = (self.collector.last_image.copy()
            if self.collector is not None and self.collector.last_image is not None else None)
        self._last_check = timestamp
        self.last_judgement = None
        if self.collector is not None:self.collector.invalidate()

    def cancel_pending(self, preserve_confirmation=False):
        count, confirmed_at = self.completion_count, self._completion_at
        self._transition_step = None
        self._transition_started_at = None
        self.pending_completion = None
        self.pending_speech = ""
        self.completion_count = 0
        self._completion_at = None
        self._last_status = None
        self.last_judgement = None
        if preserve_confirmation:
            self.completion_count, self._completion_at = count, confirmed_at
        if self.collector is not None:self.collector.invalidate()
        self.request_check()

    def step_back(self,timestamp):
        if self.step<=1 and not self.finished:return False
        self.step=max(1,self.step-1) if not self.finished else self.step
        self.finished=False
        self.cancel_pending()
        self._settle_id+=1
        self._last_check=None
        self._step_entered_at=timestamp
        self._step_baseline=None
        self.reference_image=None
        return True

    def begin_transition(self,timestamp):
        result=self.pending_completion
        if result is None:return False
        if self._transition_step==self.step:return True
        if result.method!="confirmed by the user" and timestamp-result.timestamp>25:
            self.cancel_pending()
            return False
        self._transition_step=self.step
        self._transition_started_at=timestamp
        return True

    def advance_pending(self,timestamp):
        result = self.pending_completion
        if result is None:return None
        self.pending_completion = None
        self.pending_speech = ""
        announcing=(self._transition_step==self.step and self._transition_started_at is not None
                    and timestamp-self._transition_started_at<=90)
        self._transition_step=None
        self._transition_started_at=None
        if not announcing and result.method != "confirmed by the user" and timestamp-result.timestamp > 25:
            # A long interruption means the work may have changed: check it again.
            self.completion_count = 0
            self._completion_at = None
            self.last_judgement = None
            if self.collector is not None:self.collector.invalidate()
            self.request_check()
            return None
        self._advance(result,timestamp)
        return result


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _takes_crop(judge: Any) -> bool:
    """Whether ``judge.judge`` accepts ``crop=`` (the StepJudge protocol does not require it)."""
    import inspect

    try:
        params = inspect.signature(judge.judge).parameters
    except (TypeError, ValueError, AttributeError):
        return False
    return "crop" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


class ScriptedJudge:
    """For demos and tests: each 'frame' already is the verdict."""

    name = "scripted"

    def judge(self, frame: Any, plan: TaskInstructions, step: int, crop: bool = False) -> Dict[str, Any]:
        return dict(frame)


__all__ = [
    "PlanPipeline", "PlanStep", "StepJudgement", "StepJudge", "GeminiStepJudge", "ScriptedJudge",
    "load_plan", "usable", "build_from_plan", "plan_intro", "judge_prompt", "parse_judgement",
    "encode_frame", "InstructionFormatError",
]
