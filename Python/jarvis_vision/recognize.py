"""See what is in a photo or video, and optionally compare it to what a build needs.

    export GEMINI_API_KEY=...                      # or put it in a .env file
    python3 -m jarvis_vision.recognize photo.jpg
    python3 -m jarvis_vision.recognize pile.mp4 --frames 8
    python3 -m jarvis_vision.recognize pile.jpg --build examples/builds/stacked_bricks.json

--build BUILD.json   compare what is seen against everything the build needs
--step N             ... or only what is needed through step N
--json               print machine-readable output
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .gemini import GeminiError, GeminiRecognizer
from .inventory import InventoryReport, compare, need_from_build
from .models import BuildSpec
from .perception import InventoryItem, Recognition, to_inventory
from .video import IMAGE_EXT, MIME, VIDEO_EXT, VideoError, sample_frames


def recognize_files(paths: Sequence[str], recognizer: GeminiRecognizer, frames: int = 6,
                    vocabulary: Optional[Sequence[str]] = None,
                    hint: Optional[str] = None) -> Tuple[List[Recognition], List[str]]:
    """One Recognition per image, and per sampled frame for videos."""
    recs: List[Recognition] = []
    sources: List[str] = []
    for p in paths:
        ext = Path(p).suffix.lower()
        if ext in VIDEO_EXT:
            for i, jpg in enumerate(sample_frames(p, frames)):
                recs.append(recognizer.recognize(jpg, "image/jpeg", vocabulary, hint))
                sources.append(f"{Path(p).name} frame {i + 1}")
        elif ext in IMAGE_EXT:
            recs.append(recognizer.recognize(Path(p).read_bytes(), MIME[ext], vocabulary, hint))
            sources.append(Path(p).name)
        else:
            raise ValueError(f"unsupported file type: {p}")
    return recs, sources


def vocabulary_of(build: BuildSpec) -> List[str]:
    return sorted({e.kind for s in build.steps for e in s.adds})


def _label(i: InventoryItem) -> str:
    a = ", ".join(f"{k}={v}" for k, v in sorted(i.attributes.items()))
    return f"{i.kind} ({a})" if a else i.kind


def render_report(rep: InventoryReport) -> str:
    out = []
    if rep.complete:
        out.append("You have everything this needs.")
    else:
        out.append("You are missing:")
        for l in rep.missing:
            out.append(f"  - {l.need - l.have} x {_label(InventoryItem(l.kind, l.attributes, 0, 0))}"
                       f" (need {l.need}, have {l.have})")
    for l in rep.extra:
        out.append(f"  extra, not needed: {l.have} x {_label(InventoryItem(l.kind, l.attributes, 0, 0))}")
    out += [f"  note: {s}" for s in rep.substitutes]
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Recognize parts in photos or videos.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--frames", type=int, default=6, help="frames to sample per video")
    ap.add_argument("--build")
    ap.add_argument("--step", type=int)
    ap.add_argument("--model", default=None, help="overrides GEMINI_MODEL / the default model")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        from dotenv import load_dotenv  # optional
        load_dotenv()
    except ImportError:
        pass

    build = None
    if args.build:
        try:
            build = BuildSpec.from_dict(json.loads(Path(args.build).read_text()))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"Could not read the build file: {exc!r}", file=sys.stderr)
            return 2
    try:
        recs, sources = recognize_files(args.files, GeminiRecognizer(model=args.model), args.frames,
                                        vocabulary_of(build) if build else None)
    except (GeminiError, VideoError, ValueError, OSError) as exc:
        print(f"Could not recognize: {exc}", file=sys.stderr)
        return 2
    have, notes = to_inventory(recs)
    report = compare(need_from_build(build, args.step), have) if build else None

    if args.json:
        print(json.dumps({"items": [i.to_dict() for i in have], "hand_present": any(r.hand_present for r in recs),
                          "notes": notes, "comparison": report.to_dict() if report else None}, indent=2))
        return 0
    print(f"Looked at {len(recs)} image(s). I can see:")
    for i in have:
        print(f"  {i.count} x {_label(i)}   (confidence {i.confidence:.2f})")
    if not have:
        print("  nothing I could identify with enough confidence")
    if any(r.hand_present for r in recs):
        print("A hand was in view in at least one frame; counts may be off.")
    for n in notes[:5]:
        print(f"  note: {n}")
    if report:
        print()
        print(render_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
