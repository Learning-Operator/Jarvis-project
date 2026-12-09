"""Validate semantic progress decisions against the user's actual words, not command syntax."""
import math
import re


def semantic_progress(packet,heard):
    if not isinstance(packet,dict):return None
    intent=packet.get("intent")
    basis=packet.get("basis")
    action=packet.get("step_action")
    if (intent,basis,action) not in (("completion_report","user_confirmation","next"),
        ("advance_request","user_request","next"),("back_request","user_request","back")):return None
    confidence=packet.get("intent_confidence")
    if type(confidence) not in (int,float) or not math.isfinite(confidence) or not .8<=confidence<=1:return None
    normalize=lambda text:" ".join(re.findall(r"[a-z0-9]+",str(text).lower()))
    evidence=normalize(packet.get("user_evidence") or "")
    actual=normalize(heard or "")
    if not evidence or not actual or f" {evidence} " not in f" {actual} ":return None
    if len(evidence.split())==1 and evidence!=actual:return None
    if intent=="completion_report" and re.search(r"\b(?:not|never|haven t|didn t|can t|isn t|aren t|without|before|if|until)\b",evidence):return None
    return {"intent":intent,"basis":basis,"evidence":str(packet["user_evidence"])}
