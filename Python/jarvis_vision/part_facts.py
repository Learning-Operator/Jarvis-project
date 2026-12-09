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
            if any(c == color and d == dims and f == found for c,d,f,_ in known): continue
            conflicts.append({"source_id":row.get("source_id"), "expected":f"{color} {dims} {family}", "mentioned":mention[0]})
    return conflicts


def guard_reply(text, step):
    if step_needs_review(step) and re.search(r"\b(attach|press|snap|mount|seat|replace|install|perfect|correct|exactly|goes|belongs|must|front nose|not the back)\b", text or "", re.I):
        return reviewed_step_speech(step)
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
    if step_needs_review(step):
        try:data=json.loads((step.reference or "").split("\n")[0])
        except (ValueError,TypeError):data={}
        issues=data.get("review_issues") or []
        reason=(str(issues[0]).strip()[:350] if issues else "The attachment point has not been established.")
        reason=re.sub(r"^Steps?\s+[\d ,and]+[:.]?\s*","",reason,flags=re.I)
        question=str(data.get("fit_check") or "Show the two mating faces together so I can resolve this join.").strip()
        if re.search(r"\b(?:press|push|snap|squeeze|force|slide)\b",question,re.I):
            question="Show the two mating faces together so I can resolve this join."
        return question
    return getattr(step, "spoken_instruction", "") or step.instruction
