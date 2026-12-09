"""Keep a disputed model fit claim from becoming a repeated command to undo work."""
import re

_DISPUTE = re.compile(
    r"\b(?:they|these|those|it|the (?:parts|sections|pieces|modules)) (?:are |is )?(?:fully |already |properly |correctly )?(?:connected|attached|joined|mounted|seated|installed)\b"
    r"|\bit.s (?:already |properly |correctly )?attached\b"
    r"|\b(?:take another look|look again|take a close look|doesn.t fit|can.t (?:really )?fit|nothing to snap|unstable|wobbly|won.t (?:fit|connect)|not stable|no (?:sidewall|side wall))\b", re.I)


def note_dispute(session, words):
    if words:
        words=re.sub(r"\bthey['’]re\b","they are",words,flags=re.I)
        words=re.sub(r"\bit['’]s\b","it is",words,flags=re.I)
    completed_claim=bool(words and re.search(r"\b(?:fully engaged|locked flush|snapped together|no (?:space|gap) between|already (?:connected|attached|mounted)|i (?:(?:already|literally|just) )?(?:placed|attached|connected|mounted|installed|seated|put) (?:it|that|them))\b",words,re.I))
    if not words or (not _DISPUTE.search(words) and not completed_claim):
        return False
    current=session.pipeline.step
    failed_fit=bool(re.search(r"unstable|wobbly|doesn.t fit|can.t (?:really )?fit|nothing to snap|won.t (?:fit|connect)|not stable",words,re.I))
    session.fit_dispute={"step":current,"words":words[:1500],"failed_fit":failed_fit,"reported_done":completed_claim}
    session.pipeline.disputed_step=current
    if failed_fit:
        session.pipeline.cancel_pending()
        session.pipeline._settle_id+=1
    else:
        session.pipeline.request_check()
    return True


def guard_disputed_reply(session, text, question=None):
    if getattr(session.pipeline,"disputed_step",None)!=session.pipeline.step:
        return text
    turn=session.conversation_turn
    if getattr(session,"dispute_reply_turn",None)==turn:
        return ""  # A rejected correction stops the remainder of that same reply.
    # Preserve explanations and attachment instructions. Only a repeated claim that the
    # EXISTING join is wrong (or an instruction to force a failed fit) needs replacement.
    correction_claim = re.search(r"\b(?:gap|backwards|upside down|wrong (?:piece|assembly|section)|detach|unsnap|(?:not|aren.t|isn.t|haven.t|hasn.t)\s+(?:(?:fully|properly|yet|been)\s+)*(?:connected|attached|joined|mounted|seated|snapped|engaged))\b", text or "", re.I)
    forcing_failed_fit = getattr(session,"fit_dispute",{}).get("failed_fit") and re.search(
        r"\b(?:force|harder|squeeze|push|press)\b", text or "", re.I)
    if not correction_claim and not forcing_failed_fit:
        return text
    turn=session.conversation_turn
    if getattr(session,"dispute_reply_turn",None)==turn:
        return ""
    session.dispute_reply_turn=turn
    if getattr(session,"fit_dispute",{}).get("failed_fit"):
        return ("Don’t force it. Hold the two mating faces side by side "
                "so I can reconsider how they meet.")
    return "Keep it attached; show the mating seam from the side if you want another look."
