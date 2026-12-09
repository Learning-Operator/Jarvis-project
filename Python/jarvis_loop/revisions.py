"""Atomic, bounded conversational edits to the active plan. No completion side effects."""
from copy import deepcopy
import json
from jarvis_instructions.models import TaskInstructions
from .plan import build_from_plan


def apply_revision(session, payload, expected_step):
    if not payload:
        return None
    current = session.pipeline.step
    if current != expected_step or session.pipeline.finished:
        raise ValueError("The step changed before this correction arrived.")
    if not isinstance(payload, dict) or payload.get("basis") not in ("user_correction", "current_view"):
        raise ValueError("A correction needs user or current-view evidence.")
    reason, evidence = payload.get("reason"), payload.get("evidence")
    if not all(isinstance(v, str) and 0 < len(v.strip()) <= 1500 for v in (reason, evidence)):
        raise ValueError("A correction needs a short reason and specific evidence.")
    updates = payload.get("updates")
    if not isinstance(updates, list) or not 1 <= len(updates) <= 40:
        raise ValueError("A correction needs current or future step updates.")
    draft = deepcopy(session.plan.to_dict())
    changed = set()
    for update in updates:
        if not isinstance(update, dict):
            raise ValueError("Invalid step update.")
        index = update.get("index")
        if type(index) is not int or not current <= index <= len(draft["steps"]) or index in changed:
            raise ValueError("Completed steps cannot be rewritten; update each remaining step once.")
        if any(not isinstance(update.get(k), str) or not 0 < len(update[k].strip()) <= 3000
               for k in ("instruction", "expected_result")):
            raise ValueError("Each correction needs an action and observable expected result.")
        step = draft["steps"][index-1]
        # Keep identity bindings, but retire geometric claims attached to the old instruction.
        try:
            reference = json.loads(step.get("reference") or "{}")
        except ValueError:
            reference = {}
        reference = reference if isinstance(reference, dict) else {}
        reference = {k:v for k,v in reference.items() if k in ("uses", "source_id", "inventory")}
        reference.update(live_revision=True, revision_evidence=evidence,
                         geometry_unverified=True)
        step.update(instruction=update["instruction"].strip(), expected_result=update["expected_result"].strip(),
                    spoken_instruction=str(update.get("spoken_instruction") or update["instruction"])[:3000],
                    reference=json.dumps(reference), common_mistakes=[], pick_up="", placement="")
        changed.add(index)
    meta = draft.setdefault("meta", {})
    version = int(meta.get("live_plan_revision", 0)) + 1
    meta["live_plan_revision"] = version
    meta["revision_history"] = [*meta.get("revision_history", []),
        {"revision":version,"step":current,"reason":reason,"evidence":evidence,
         "basis":payload["basis"],"before":[session.plan.steps[i-1].to_dict() for i in sorted(changed)],
         "updates":deepcopy(updates)}][-30:]
    for key in ("reference_build", "spatial_program", "geometry_source"):
        meta.pop(key, None)
    candidate = TaskInstructions.from_dict(draft)  # validate everything before mutating session
    session.plan = candidate
    pipe = session.pipeline
    pipe.disputed_step = None
    session.fit_dispute = None
    pipe.plan = candidate
    pipe.build = build_from_plan(candidate)
    session.engine.build = pipe.build
    session.engine.last_result = None
    session.engine._spoken_mistake = None
    pipe.cancel_pending()
    pipe._settle_id += 1  # invalidate in-flight judgements against the old instructions
    pipe.reference_image = None
    pipe._step_baseline = None
    pipe._last_check = None
    pipe.last_fast = pipe.last_confirmation = None
    # A calibrated circuit checker encodes the OLD placement graph; retire it on a plan change.
    if pipe.fast is not None:
        from .scene import SceneWatcher
        pipe.fast = SceneWatcher()
    pipe._step_entered_at = session.now()
    session.advance_requested = False
    session.geometry_steps = {i:v for i,v in session.geometry_steps.items() if i < min(changed)}
    return {"revision":version,"reason":reason,"steps":sorted(changed)}
