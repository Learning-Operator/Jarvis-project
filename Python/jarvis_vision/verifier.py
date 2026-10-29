"""Deterministic step verification: diff the observed scene against the build spec.

Design choice: verification is NOT a vision-model opinion. Perception turns
pixels into a structured scene; this module compares that structure to the
expected structure. That makes mistakes explainable (typed errors), cheap to
run every frame, and unit-testable without any images.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from .models import (
    BuildSpec,
    ErrorType,
    Piece,
    PieceError,
    SceneState,
    Status,
    VerificationResult,
    rotation_equivalent,
)


@dataclass
class VerifierConfig:
    # Observations below this confidence are treated as "maybe a piece", not a piece.
    min_piece_confidence: float = 0.5
    # Mistakes backed by observations below this confidence downgrade to UNCERTAIN.
    uncertain_below: float = 0.65


def _dist(a: Piece, b: Piece) -> int:
    return abs(a.x - b.x) + abs(a.y - b.y) + 2 * abs(a.layer - b.layer)


def _same_pos(a: Piece, b: Piece) -> bool:
    return a.position == b.position


def _exact(e: Piece, o: Piece) -> bool:
    return (
        e.piece_type == o.piece_type
        and e.color == o.color
        and _same_pos(e, o)
        and rotation_equivalent(e.piece_type, e.rotation, o.rotation)
    )


def _wrong_orientation(e: Piece, o: Piece) -> bool:
    return (
        e.piece_type == o.piece_type
        and e.color == o.color
        and _same_pos(e, o)
        and not rotation_equivalent(e.piece_type, e.rotation, o.rotation)
    )


def _wrong_color(e: Piece, o: Piece) -> bool:
    return e.piece_type == o.piece_type and e.color != o.color and _same_pos(e, o)


def _wrong_piece(e: Piece, o: Piece) -> bool:
    return e.piece_type != o.piece_type and _same_pos(e, o)


def _wrong_position(e: Piece, o: Piece) -> bool:
    return e.piece_type == o.piece_type and e.color == o.color and not _same_pos(e, o)


Predicate = Callable[[Piece, Piece], bool]


def _pair_up(
    exp: List[Piece], obs: List[Piece], rem_e: List[int], rem_o: List[int], pred: Predicate
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy nearest-first pairing of remaining expected/observed pieces."""
    cands = [
        (_dist(exp[i], obs[j]), i, j)
        for i in rem_e
        for j in rem_o
        if pred(exp[i], obs[j])
    ]
    cands.sort()
    used_e, used_o = set(), set()
    pairs: List[Tuple[int, int]] = []
    for _, i, j in cands:
        if i in used_e or j in used_o:
            continue
        used_e.add(i)
        used_o.add(j)
        pairs.append((i, j))
    return (
        pairs,
        [i for i in rem_e if i not in used_e],
        [j for j in rem_o if j not in used_o],
    )


def verify(
    scene: SceneState,
    build: BuildSpec,
    step: int,
    config: Optional[VerifierConfig] = None,
) -> VerificationResult:
    """Verify ``scene`` against ``step`` of ``build``.

    Semantics: "is the table consistent with step N being done or underway?"
      * pieces of step N that are simply not placed yet -> ``pending`` (not a mistake)
      * anything else that differs from the spec -> a typed ``PieceError``
    """
    cfg = config or VerifierConfig()
    ts = scene.timestamp

    if scene.hand_present:
        return VerificationResult(
            build_id=build.build_id, step=step, status=Status.UNCERTAIN,
            confidence=0.0, timestamp=ts, reason="hand_in_frame",
        )

    exp = build.expected_through(step)
    new_in_step = {id(p) for p in build.adds_in(step)}
    obs = [p for p in scene.pieces if p.confidence >= cfg.min_piece_confidence]
    weak = [p for p in scene.pieces if p.confidence < cfg.min_piece_confidence]

    rem_e = list(range(len(exp)))
    rem_o = list(range(len(obs)))
    errors: List[PieceError] = []
    matched_conf: List[float] = []

    exact, rem_e, rem_o = _pair_up(exp, obs, rem_e, rem_o, _exact)
    matched_conf += [obs[j].confidence for _, j in exact]

    for pred, etype in (
        (_wrong_orientation, ErrorType.WRONG_ORIENTATION),
        (_wrong_color, ErrorType.WRONG_COLOR),
        (_wrong_piece, ErrorType.WRONG_PIECE),
        (_wrong_position, ErrorType.WRONG_POSITION),
    ):
        pairs, rem_e, rem_o = _pair_up(exp, obs, rem_e, rem_o, pred)
        for i, j in pairs:
            errors.append(PieceError(etype, exp[i], obs[j], obs[j].confidence))

    pending: List[Piece] = []
    for i in rem_e:
        if id(exp[i]) in new_in_step:
            pending.append(exp[i])          # simply not placed yet
        else:
            errors.append(PieceError(ErrorType.MISSING_PIECE, exp[i], None, 1.0))

    later = build.adds_after(step)
    for j in rem_o:
        detail = None
        for k, p in later:
            if _exact(p, obs[j]):
                detail = f"belongs_to_step_{k}"
                break
        errors.append(PieceError(ErrorType.EXTRA_PIECE, None, obs[j], obs[j].confidence, detail))

    # ---- decide status ----
    if errors:
        weak_positions = {w.position for w in weak}
        ambiguous = any(
            e.expected is not None and e.expected.position in weak_positions for e in errors
        )
        low_conf = any(e.confidence < cfg.uncertain_below for e in errors)
        if ambiguous or low_conf:
            return VerificationResult(
                build_id=build.build_id, step=step, status=Status.UNCERTAIN,
                confidence=min(e.confidence for e in errors), timestamp=ts,
                errors=errors, pending=pending,
                reason="low_confidence_detection",
            )
        return VerificationResult(
            build_id=build.build_id, step=step, status=Status.INCORRECT,
            confidence=min(e.confidence for e in errors), timestamp=ts,
            errors=errors, pending=pending,
        )

    conf = min(matched_conf) if matched_conf else 1.0
    status = Status.IN_PROGRESS if pending else Status.CORRECT
    return VerificationResult(
        build_id=build.build_id, step=step, status=status,
        confidence=conf, timestamp=ts, pending=pending,
    )
