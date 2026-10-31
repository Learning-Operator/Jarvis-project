"""Deterministic step verification: diff the observed scene against the build spec.

Design choice: verification is NOT a vision model's opinion. Perception turns
pixels into a structured scene; this module compares that structure to the
expected structure. That makes mistakes explainable (typed errors), cheap to
run every frame, and unit-testable without any images.

The comparison is domain-neutral. What "same place" and "same orientation" mean
comes from the build's Domain (see domains.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from .domains import Domain, get_domain
from .models import (
    BuildSpec,
    Entity,
    EntityError,
    ErrorType,
    SceneState,
    Status,
    VerificationResult,
)


@dataclass
class VerifierConfig:
    # Observations below this confidence are treated as "maybe something", not a detection.
    min_entity_confidence: float = 0.5
    # Mistakes backed by observations below this confidence downgrade to UNCERTAIN.
    uncertain_below: float = 0.65


Predicate = Callable[[Entity, Entity], bool]


def _differing_attributes(e: Entity, o: Entity) -> List[str]:
    names = set(e.attributes) | set(o.attributes)
    return sorted(n for n in names if e.attributes.get(n) != o.attributes.get(n))


def _rules(dom: Domain) -> Tuple[Predicate, List[Tuple[Predicate, ErrorType]]]:
    """Build the matching predicates for a domain: exact first, then near-misses."""

    def same_kind_attrs(e: Entity, o: Entity) -> bool:
        return e.kind == o.kind and e.attributes == o.attributes

    def exact(e: Entity, o: Entity) -> bool:
        return (
            same_kind_attrs(e, o)
            and dom.same_location(e.location, o.location)
            and dom.orientation_equivalent(e.kind, e.orientation, o.orientation)
        )

    def wrong_orientation(e: Entity, o: Entity) -> bool:
        return (
            same_kind_attrs(e, o)
            and dom.same_location(e.location, o.location)
            and not dom.orientation_equivalent(e.kind, e.orientation, o.orientation)
        )

    def wrong_attribute(e: Entity, o: Entity) -> bool:
        return (
            e.kind == o.kind
            and dom.same_location(e.location, o.location)
            and e.attributes != o.attributes
        )

    def wrong_kind(e: Entity, o: Entity) -> bool:
        return e.kind != o.kind and dom.same_location(e.location, o.location)

    def wrong_location(e: Entity, o: Entity) -> bool:
        return same_kind_attrs(e, o) and not dom.same_location(e.location, o.location)

    return exact, [
        (wrong_orientation, ErrorType.WRONG_ORIENTATION),
        (wrong_attribute, ErrorType.WRONG_ATTRIBUTE),
        (wrong_kind, ErrorType.WRONG_KIND),
        (wrong_location, ErrorType.WRONG_LOCATION),
    ]


def _pair_up(
    dom: Domain,
    exp: List[Entity],
    obs: List[Entity],
    rem_e: List[int],
    rem_o: List[int],
    pred: Predicate,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy nearest-first pairing of remaining expected/observed entities."""
    cands = [
        (dom.distance(exp[i].location, obs[j].location), i, j)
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

    Semantics: "is the world consistent with step N being done or underway?"
      * entities of step N that are simply not there yet -> ``pending`` (not a mistake)
      * anything else that differs from the spec -> a typed ``EntityError``

    Raises ValueError if the scene and build are from different domains.
    """
    cfg = config or VerifierConfig()
    dom = get_domain(build.domain)
    if scene.domain != build.domain:
        raise ValueError(
            f"scene domain {scene.domain!r} does not match build domain {build.domain!r}"
        )
    ts = scene.timestamp

    def result(status: Status, confidence: float, **kw) -> VerificationResult:
        return VerificationResult(
            build_id=build.build_id, step=step, status=status, confidence=confidence,
            timestamp=ts, domain=build.domain, **kw,
        )

    if scene.hand_present:
        return result(Status.UNCERTAIN, 0.0, reason="hand_in_frame")

    exp = build.expected_through(step)
    new_in_step = {id(e) for e in build.adds_in(step)}
    obs = [e for e in scene.entities if e.confidence >= cfg.min_entity_confidence]
    weak = [e for e in scene.entities if e.confidence < cfg.min_entity_confidence]

    rem_e = list(range(len(exp)))
    rem_o = list(range(len(obs)))
    errors: List[EntityError] = []
    matched_conf: List[float] = []

    exact, near_misses = _rules(dom)
    pairs, rem_e, rem_o = _pair_up(dom, exp, obs, rem_e, rem_o, exact)
    matched_conf += [obs[j].confidence for _, j in pairs]

    for pred, etype in near_misses:
        pairs, rem_e, rem_o = _pair_up(dom, exp, obs, rem_e, rem_o, pred)
        for i, j in pairs:
            detail = ",".join(_differing_attributes(exp[i], obs[j])) if etype == ErrorType.WRONG_ATTRIBUTE else None
            errors.append(EntityError(etype, exp[i], obs[j], obs[j].confidence, detail))

    pending: List[Entity] = []
    for i in rem_e:
        if id(exp[i]) in new_in_step:
            pending.append(exp[i])          # simply not there yet
        else:
            errors.append(EntityError(ErrorType.MISSING_ITEM, exp[i], None, 1.0))

    later = build.adds_after(step)
    for j in rem_o:
        detail = None
        for k, e in later:
            if exact(e, obs[j]):
                detail = f"belongs_to_step_{k}"
                break
        errors.append(EntityError(ErrorType.EXTRA_ITEM, None, obs[j], obs[j].confidence, detail))

    if errors:
        ambiguous = any(
            err.expected is not None
            and any(dom.same_location(err.expected.location, w.location) for w in weak)
            for err in errors
        )
        low_conf = any(err.confidence < cfg.uncertain_below for err in errors)
        conf = min(err.confidence for err in errors)
        if ambiguous or low_conf:
            return result(Status.UNCERTAIN, conf, errors=errors, pending=pending,
                          reason="low_confidence_detection")
        return result(Status.INCORRECT, conf, errors=errors, pending=pending)

    conf = min(matched_conf) if matched_conf else 1.0
    status = Status.IN_PROGRESS if pending else Status.CORRECT
    return result(status, conf, pending=pending)
