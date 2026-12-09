"""Scope spoken actions to the active step, not the future recipe."""
import json
import re


def setup_step(step):
    raw=getattr(step,"reference","") or ""
    try:
        data=json.loads(raw.split("\n")[0])
    except (ValueError,TypeError):data={}
    if isinstance(data,dict) and data.get("action_type")=="setup":return True
    return bool(re.search(r"\bAction type:\s*setup\b",raw,re.I))


def guard_step_scope(plan,index,text):
    step=plan.steps[index-1]
    if not setup_step(step):return text
    # Describing an already assembled piece is not an instruction to make a future join.
    description = re.search(r"\b(?:you(?:'re|’re| are) holding|(?:this|that|it) (?:is|looks like)|(?:piece|part|plate|tile|brick) (?:has|with))\b", text or "", re.I)
    procedure = re.search(r"(?:^|[.!?]\s+)(?:(?:yes|no|now|next|then|please)[, ]+)*(?:attach|connect|snap|join|mount|press|put|lower|slide|place|rotate|turn)\b|\b(?:need to|should|must|not (?:fully )?(?:attached|connected)|aren.t|isn.t|gap|not yet)\b", text or "", re.I)
    if description and not procedure:
        return text
    # A setup step may position the anchor; it cannot instruct the next physical join.
    if re.search(r"\b(?:attach(?:ed)?|connect(?:ed)?|snap(?:ped)?|join(?:ed)?|mount(?:ed)?|gap|engaged|seam|press .*together|lower .*onto|on top of|underneath)\b",text or "",re.I):
        return step.spoken_instruction or step.instruction
    return text
