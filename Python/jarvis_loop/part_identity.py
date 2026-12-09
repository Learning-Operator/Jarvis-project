"""Describe the bound part and retain explicit user role corrections for that part."""
import ast
import json
import re
from copy import deepcopy
from jarvis_vision.part_facts import step_sources


def target_part(plan,index):
    step=plan.steps[index-1]
    rows=step_sources(step)
    try:reference=json.loads(step.reference.split("\n")[0])
    except (ValueError,AttributeError):reference={}
    moving=(reference.get("connection") or {}).get("moving_source_id")
    matches=[row for row in rows if row.get("source_id")==moving]
    return matches[0] if len(matches)==1 else rows[0] if len(rows)==1 else None


def appearance(row):
    if not row:return ""
    from jarvis_vision.photo_evidence import neutralize_scan_roles
    row=deepcopy(row);row.setdefault("attributes",{})
    neutralize_scan_roles([row])
    attrs=row["attributes"]
    details=attrs.get("visual_landmarks") or attrs.get("description") or ""
    if isinstance(details,str) and len(details)<2000 and details.startswith("["):
        try:details=ast.literal_eval(details)
        except (ValueError,SyntaxError):pass
    if isinstance(details,list):details=", ".join(str(item) for item in details[:4])
    details=" ".join(str(details).replace("_"," ").split())
    details=re.sub(r"\b(?:front|rear|bumper|grille?|intake|exhaust)\b"," ",details,flags=re.I)
    details=" ".join(details.split())
    if not details:
        details=" ".join(str(value).replace("_"," ") for value in (attrs.get("color",""),row.get("kind","")) if value)
    return details[:350]


def part_question(text):
    text=" ".join(re.findall(r"[a-z]+",(text or "").lower()))
    return bool(re.search(r"\bwhat (?:does|do) (?:it|the (?:part|piece)|that (?:part|piece)) look like\b|\bdescribe (?:how it looks|it|the (?:part|piece))\b",text))


def part_question_reply(plan,index,text):
    if not part_question(text):return None
    row=target_part(plan,index)
    if not row:return "Do you mean the piece to add, or the section you’re holding?"
    detail=appearance(row)
    return f"Look for the {detail}." if detail else "Point to the piece you want me to identify."


def note_role_correction(session,text):
    match=re.search(r"\b(?:it|that (?:piece|part|section|module)) (?:goes|belongs) (?:at|on|in|to) (?:the )?(back|rear|front)\b",text or "",re.I)
    if not match:return False
    if re.search(r"\b(?:should|could|would|might|maybe|think|does|doesn.t|not|don.t)\b",(text or "")[:match.start()],re.I):return False
    row=target_part(session.plan,session.pipeline.step)
    if not row or not row.get("source_id"):return False
    role="rear" if match[1].lower() in ("back","rear") else "front"
    roles=session.plan.meta.setdefault("live_part_roles",{})
    if roles.get(row["source_id"])==role:return False
    roles[row["source_id"]]=role
    row.setdefault("attributes",{})["user_role"]=role
    detail=appearance(row)
    fact=f"The user explicitly corrected the placement of the part identified by {detail}: it belongs at the {role}. This overrides earlier guessed front/rear role names."
    facts=session.plan.meta.setdefault("user_confirmed_facts",[])
    prefix=f"The user explicitly corrected the placement of the part identified by {detail}:"
    facts[:]=[existing for existing in facts if not (isinstance(existing,str) and existing.startswith(prefix))]
    facts.append(fact)
    session.plan.meta["live_plan_revision"]=int(session.plan.meta.get("live_plan_revision",0))+1
    session.geometry_steps={index:value for index,value in session.geometry_steps.items() if index<session.pipeline.step}
    session.pipeline.reference_image=None
    session.pipeline.last_judgement=None
    session.pipeline.cancel_pending()
    session.pipeline._settle_id+=1
    for key in ("reference_build","spatial_program","geometry_source"):session.plan.meta.pop(key,None)
    from jarvis_vision.visual_context import load_visual_context
    from jarvis_vision.project_facts import save_project_facts
    views=load_visual_context(session.plan.meta)
    if len(views)>=2:save_project_facts([(view["data"],view["mime"]) for view in views[:2]],facts)
    return True


def guard_role_reply(session,text):
    row=target_part(session.plan,session.pipeline.step)
    if not row:return text
    role=session.plan.meta.get("live_part_roles",{}).get(row.get("source_id"))
    if not role:return text
    opposite=r"front (?:grille|grill|bumper|nose)|(?:goes|belongs|attaches|mounts)[^.?!]{0,55}\bfront\b" if role=="rear" else r"(?:goes|belongs|attaches|mounts)[^.?!]{0,55}\b(?:rear|back)\b"
    if re.search(opposite,text or "",re.I):return f"The {appearance(row)} belongs at the {role}."
    return text
