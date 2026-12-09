"""Independent, plan-blind observations gate consequential photo-assembly judgements.

Image boxes locate parts; they do not prove 3D contact or hidden stud engagement.
"""
import json
import math
import re


def connection_for(plan, step):
    try:
        data=json.loads(plan.steps[step-1].reference.split("\n")[0])
    except (ValueError,AttributeError,IndexError):return None
    connection=data.get("connection")
    if not isinstance(connection,dict):return None
    a,b=connection.get("moving_source_id"),connection.get("anchor_source_id")
    if not a or not b or a==b:return None
    rows=[row for row in data.get("uses",[]) if isinstance(row,dict) and row.get("source_id") in (a,b)]
    if {row.get("source_id") for row in rows}!={a,b}:return None
    return a,b,rows


def observer_prompt(rows):
    # Remove inferred role/placement requirements, keeping appearance and source IDs only.
    from copy import deepcopy
    from jarvis_vision.photo_evidence import neutralize_scan_roles
    rows=deepcopy(rows)
    neutralize_scan_roles(rows)
    for row in rows:
        row["attributes"]={k:v for k,v in row.get("attributes",{}).items()
            if k in ("color","description","visual_landmarks","size","material")}
    return (
        "NEUTRAL CURRENT-WORKSPACE OBSERVATION. You are NOT given an assembly instruction or "
        "desired placement. Do not decide what the user should do. Match the named physical "
        "sections from the historical source photos to the ACTUAL CURRENT CAMERA image. "
        "Historical photos identify parts only; never report their historical arrangement as "
        "the current arrangement. Use at least two distinct visible landmarks for each identity; "
        "black color alone is insufficient. If ambiguous, set visible:false. "
        "Locate each in the current image with a normalized [ymin,xmin,ymax,xmax] box, 0..1. "
        "Describe the actual shared mating seam if visible. An open cockpit, intentional channel, "
        "or space between rails is NOT a disconnected joint. Overlapping 2D boxes do NOT prove "
        "engagement, and image-up/down does NOT establish physical over/under. A rotated whole "
        "object is not a bad connection. For hidden engagement or occluded mating faces, use unknown. "
        "Report contact:engaged only when the actual seated mating surfaces can be identified; "
        "separated only for a visible gap at those mating surfaces, not an intentional body opening. "
        "Return JSON {objects:[{source_id,visible:boolean,box:[number,number,number,number],"
        "landmarks:[string,string],confidence:number,view_id:string}],joint:{a:source_id,b:source_id,view_id:string,"
        "box:[number,number,number,number],mating_faces_visible:boolean,contact:engaged|separated|unknown,"
        "a_surface:string,b_surface:string,depth_relation:a_above_b|a_below_b|level|unknown,"
        "evidence:string},seen:string}. Use view_id=overview for full-image boxes; when measuring a box within a labelled current detail crop, use its detail_N view_id so code can map it correctly. Known appearance identities: "+json.dumps(rows))


def valid_box(box):
    return (isinstance(box,list) and len(box)==4 and
        all(type(v) in (int,float) and math.isfinite(v) for v in box) and
        0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1)


def observed_joint(observation,a,b):
    if not isinstance(observation,dict):return None
    objects=observation.get("objects")
    if not isinstance(objects,list):return None
    for source in (a,b):
        matches=[obj for obj in objects if isinstance(obj,dict) and obj.get("source_id")==source]
        if len(matches)!=1:return None
        obj=matches[0]
        landmarks=obj.get("landmarks")
        confidence=obj.get("confidence")
        if (obj.get("visible") is not True or not valid_box(obj.get("box")) or
            type(confidence) not in (int,float) or not math.isfinite(confidence) or not .8<=confidence<=1 or
            not isinstance(landmarks,list) or len({v.strip().lower() for v in landmarks if isinstance(v,str) and v.strip()})<2):return None
    joint=observation.get("joint")
    if isinstance(joint,dict) and joint.get("a")==b and joint.get("b")==a:
        joint={**joint,"a":a,"b":b,"a_surface":joint.get("b_surface"),"b_surface":joint.get("a_surface"),
            "depth_relation":{"a_above_b":"a_below_b","a_below_b":"a_above_b"}.get(joint.get("depth_relation"),joint.get("depth_relation"))}
    if (not isinstance(joint,dict) or joint.get("a")!=a or joint.get("b")!=b or
        joint.get("mating_faces_visible") is not True or not valid_box(joint.get("box")) or
        any(not isinstance(joint.get(key),str) or not joint[key].strip() for key in ("evidence","a_surface","b_surface"))):return None
    return joint


def audit_placement(verdict,observation,connection):
    """No state promotion: independent observation can veto, never manufacture completion."""
    a,b,_=connection
    out={**verdict,"placement_observation":observation}
    joint=observed_joint(observation,a,b)
    state=verdict.get("state")
    reason=None
    if joint is None or joint.get("contact") not in ("engaged","separated"):
        reason="joint_not_independently_visible"
    elif state=="done" and joint["contact"]!="engaged":
        reason="independent_observation_disagrees"
    elif state=="mistake":
        # A separated joint can support a separation warning, never a guessed rotation or undo.
        text=" ".join(str(verdict.get(k) or "") for k in ("problem","fix"))
        if joint["contact"]!="separated" or re.search(r"\b(?:flip|rotate|backwards|upside down|detach|unsnap|front|rear|behind)\b",text,re.I):
            reason="correction_not_independently_supported"
    elif state=="in_progress" and joint["contact"]=="engaged":
        reason="independent_observation_disagrees"
    if reason:
        out.update(state="unclear",step_action="stay",problem=None,fix=None,transition_speech=None,
                   view_hint="Hold the two mating faces in view together.",evidence_reason=reason)
    return out


def guard_placement_reply(session,text):
    """Conversational speech must obey the same contact evidence as automatic corrections."""
    connection=connection_for(session.plan,session.pipeline.step)
    if not connection or not session.plan.meta.get("visual_context"):return text
    # Guard claims about the ACTUAL joint, not instructions about a desired location.
    # "Put it beside the blue piece, not on top" is not a claim that an existing joint is wrong.
    negative_contact=re.search(r"\b(?:not|aren.t|isn.t|haven.t|hasn.t)\s+(?:(?:fully|properly|yet|been)\s+)*(?:connected|attached|joined|snapped|seated|engaged|mounted|secured|latched|slotted|inserted|aligned|flush)\b|\b(?:gap|still separated|still apart)\b",text or "",re.I)
    undo=re.search(r"\b(?:backwards|upside down|wrong (?:piece|assembly|section)|detach|unsnap)\b",text or "",re.I)
    false_fit=undo or negative_contact
    if not false_fit:return text
    result=session.pipeline.last_judgement
    observation=getattr(result,"placement_observation",{}) if result and result.step==session.pipeline.step else {}
    collector=session.pipeline.collector
    current=collector is not None and collector.selected_is_current(session.latest_frame)
    joint=observed_joint(observation,connection[0],connection[1]) if current else None
    if joint and joint.get("contact")=="separated" and not re.search(r"\b(?:backwards|upside down|wrong|detach|unsnap)\b",text,re.I):return text
    turn=session.conversation_turn
    if getattr(session,"placement_reply_turn",None)==turn:return ""
    session.placement_reply_turn=turn
    return "Keep the parts where they are and turn the mating seam toward the camera."
