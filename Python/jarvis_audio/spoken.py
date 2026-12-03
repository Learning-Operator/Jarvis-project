"""Turn a fix into something short enough to say out loud.

Deterministic on purpose: a correction that must arrive in about two seconds should not wait
on a model. Templates cover the common fixes; anything else is shortened and cleaned so it
can be spoken. Nothing here is specific to LEGO: a "thing" is whatever the domain calls it.
"""
from __future__ import annotations

import re
from typing import Optional

MAX_WORDS = 14

_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
              8: "eight", 9: "nine", 10: "ten"}
_DIRECTIONS = {"left", "right", "up", "down", "forward", "back", "backward", "forwards"}
_OPPOSITE = {"left": "right", "right": "left", "up": "down", "down": "up",
             "forward": "back", "back": "forward"}
_UNITS = {"hole": "hole", "holes": "hole", "stud": "stud", "studs": "stud", "row": "row",
          "rows": "row", "pin": "pin", "pins": "pin", "step": "step", "steps": "step",
          "space": "space", "spaces": "space", "mm": "millimeter", "cm": "centimeter"}
_FILLER = re.compile(r"^(please|now|ok(ay)?|so|well|just|you (should|need to|can|could)|"
                     r"try to|make sure (to|that you)|it looks like|i think)[ ,]+", re.I)


def number_word(n: int) -> str:
    return _NUM_WORDS.get(n, str(n))


def _unit(unit: Optional[str], n: int) -> str:
    base = _UNITS.get((unit or "").lower(), unit or "")
    return base if n == 1 or not base else base + ("es" if base.endswith("ch") else "s")


def move(thing: str, direction: str, amount: int = 1, unit: str = "hole") -> str:
    """'Move that wire one hole to the left.'"""
    d = direction.lower()
    if d not in _DIRECTIONS:
        raise ValueError(f"unknown direction: {direction}")
    d = {"backward": "back", "forwards": "forward"}.get(d, d)
    amt = max(1, int(amount))
    where = f"to the {d}" if d in ("left", "right") else d
    return f"Move that {thing} {number_word(amt)} {_unit(unit, amt)} {where}."


def remove(thing: str) -> str:
    return f"Take that {thing} off."


def add(thing: str, where: Optional[str] = None) -> str:
    return f"Add a {thing}" + (f" {where}." if where else ".")


def rotate(thing: str, degrees: int = 90, direction: str = "clockwise") -> str:
    deg = {90: "a quarter turn", 180: "a half turn", 270: "three quarter turns"}.get(
        degrees % 360, f"{degrees} degrees")
    return f"Turn that {thing} {deg} {direction}."


def swap(wrong: str, right: str) -> str:
    return f"That's the wrong {wrong}. Use the {right}."


def ok(thing: Optional[str] = None) -> str:
    return "That's right. Keep going." if not thing else f"That {thing} is right."


def speakable(text: str) -> str:
    """Clean text so a speech engine reads it naturally."""
    t = re.sub(r"```.*?```", " ", text or "", flags=re.S)          # code blocks
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)                 # links keep their text
    t = re.sub(r"[*_#>]+", "", t)                                   # markdown marks
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)
    t = re.sub(r"\b(\d+)\s*[x×]\s*(\d+)\b",                        # 2x4 -> two by four
               lambda m: f"{number_word(int(m[1]))} by {number_word(int(m[2]))}", t)
    t = re.sub(r"\b(\d+)\s*%", r"\1 percent", t)
    t = re.sub(r"\bR(\d+)\b", r"R \1", t)                           # R1 -> R 1
    t = re.sub(r"\s*\n+\s*", ". ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return re.sub(r"\.\s*\.", ".", t)


def shorten(text: str, max_words: int = MAX_WORDS) -> str:
    """First sentence, filler dropped, capped near max_words at a natural break."""
    t = speakable(text)
    if not t:
        return ""
    first = re.split(r"(?<=[.!?])\s+", t, maxsplit=1)[0]
    while True:
        stripped = _FILLER.sub("", first)
        if stripped == first:
            break
        first = stripped
    first = first[:1].upper() + first[1:]
    words = first.split()
    if len(words) > max_words:
        cut = words[:max_words]
        text_cut = " ".join(cut)
        # prefer ending at a comma/semicolon in the back half so the sentence still sounds finished
        m = max(text_cut.rfind(","), text_cut.rfind(";"))
        text_cut = text_cut[:m] if m > len(text_cut) // 2 else text_cut
        first = text_cut.rstrip(",;:") + "."
    elif first and first[-1] not in ".!?":
        first += "."
    return first


def from_fix(fix: Optional[str], thing: Optional[str] = None) -> str:
    """Spoken form of a free-text fix from the step check. Empty if there is nothing to say."""
    if not fix or not fix.strip():
        return ""
    m = re.search(r"move (?:the |that )?(?P<t>[\w\- ]{1,24}?) (?:by )?(?P<n>\d+|one|two|three|four|five) "
                  r"(?P<u>holes?|studs?|rows?|pins?|spaces?)\s*(?:to the )?(?P<d>left|right|up|down|forward|back)",
                  fix, re.I)
    if m:
        n = m["n"].lower()
        amt = int(n) if n.isdigit() else {v: k for k, v in _NUM_WORDS.items()}[n]
        return move(m["t"].strip(), m["d"], amt, m["u"])
    return shorten(fix)
