"""Wording rules shared by the planning prompt (generator.py) and the checks on a finished plan (critique.py).

Standard library only, so the prompt and the checker can never disagree about what counts as vague.
"""
from __future__ import annotations

import re
from typing import List

# (what the person would read, how to find it). Each is something a beginner cannot act on.
VAGUE = (
    ("attach it", re.compile(r"\battach(?:es|ed|ing)?\s+(?:it|them|this|that)\b", re.I)),
    ("the piece", re.compile(r"\bthe\s+pieces?\b", re.I)),
    ("as shown", re.compile(r"\bas\s+shown\b", re.I)),
    ("adjust", re.compile(r"\badjust\w*", re.I)),
    ("properly", re.compile(r"\bproperly\b", re.I)),
    ("carefully", re.compile(r"\bcarefully\b", re.I)),
    ("make sure", re.compile(r"\bmake\s+sure\b", re.I)),
)

LEGO_PART = re.compile(r"(?:^|\s)(?:brick|plate|tile)_\d+x\d+$")


def vague_phrases(text: str) -> List[str]:
    """The vague phrases (as listed in VAGUE) that appear in ``text``, in list order."""
    return [label for label, rx in VAGUE if rx.search(text or "")]


def banned_list() -> str:
    """The same phrases as a quoted list, for the prompt."""
    return ", ".join(f'"{label}"' for label, _ in VAGUE)


def is_lego_part(name: str) -> bool:
    """True for a part name such as 'red brick_2x4' or 'plate_1x8'."""
    return bool(LEGO_PART.search(name))
