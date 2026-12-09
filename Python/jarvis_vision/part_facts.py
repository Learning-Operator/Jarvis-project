"""Catch concrete part-family contradictions without pretending the scan is infallible."""
import json
import re

WORDS = {"one":"1","two":"2","three":"3","four":"4","five":"5","six":"6","seven":"7","eight":"8","nine":"9","ten":"10"}

def normalize(text):
    text = str(text).lower().replace("_", " ").replace("×", "x")
    for word, digit in WORDS.items(): text = re.sub(r"\b"+word+r"\b", digit, text)
    return re.sub(r"(\d+)\s*(?:by|x)\s*(\d+)", r"\1x\2", text)


def step_sources(step):
    try:
        data = json.loads((step.reference or "").split("\n")[0])
        return [row for row in data.get("uses", []) if isinstance(row, dict)]
    except (ValueError, AttributeError, TypeError): return []


def identity_conflicts(text, rows):
    text = normalize(text)
    known = []
    for row in rows:
        match = re.fullmatch(r"(plate|tile|brick) (\d+x\d+)", normalize(row.get("kind", "")))
        if match:
            known.append((normalize(row.get("attributes", {}).get("color", "")), match[2], match[1], row))
    conflicts = []
    for color, dims, family, row in known:
        if not color: continue
        pattern = r"\b"+re.escape(color)+r"\b([^.,;\n]{0,45}?)\b(plates?|tiles?|bricks?)\b"
        for mention in re.finditer(pattern, text):
            found = mention[2].rstrip("s")
            dimension = re.search(r"\d+x\d+", mention[1])
            if dimension and dimension[0] != dims: continue
            if found == family: continue
            if any(c == color and f == found and (not dimension or d == dimension[0]) for c,d,f,_ in known): continue
            conflicts.append({"source_id":row.get("source_id"), "expected":f"{color} {dims} {family}", "mentioned":mention[0]})
    return conflicts


def placement_guidance_question(text):
    """Instructions about the intended position are distinct from judging an existing fit."""
    return bool(re.search(r"\b(?:where (?:to|do|should|would|can|i)|how (?:do|should|would|can|to)|which (?:plate|row|stud|side|piece|surface)|what (?:do|should|would|can) i do|what do we do|tell me (?:where|how)|elaborate|explain|break (?:it|that|this) down)\b", text or "", re.I))


def guard_reply(text, step, question=None):
    # Review is a verification state, not a blacklist of words the assistant may explain.
    # Keep concrete inventory contradictions guarded without replacing placement/count answers.
    conflicts = identity_conflicts(text, step_sources(step))
    if not conflicts: return text
    expected = conflicts[0]["expected"]
    return f"Hold the {expected} so its surface is visible."


def step_needs_review(step):
    try:
        data = json.loads((step.reference or "").split("\n")[0])
        return data.get("review_required") is True
    except (ValueError, AttributeError, TypeError): return False


def reviewed_step_speech(step):
    """Review status belongs to verification/UI; it must not erase the planned action."""
    return getattr(step, "spoken_instruction", "") or step.instruction
