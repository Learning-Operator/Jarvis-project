"""Command line for the assembly graph.

    python -m jarvis_assembly check examples/assemblies/small_shelf.json          # problems + every step
    python -m jarvis_assembly check examples/assemblies/small_shelf.json --step 3  # one step's reference
    python -m jarvis_assembly check FILE --json                                    # states as JSON
    python -m jarvis_assembly from-build examples/builds/stacked_bricks.json --out /tmp/stacked.json
    python -m jarvis_assembly plan FILE > plan.json        # what `python -m jarvis_loop.live --plan` follows
    python -m jarvis_assembly generate "build a small two-shelf bookcase" --out shelf.json   # needs a model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import load_assembly
from .model import AssemblyFormatError
from .plan import to_task_instructions
from .solve import check_assembly
from .state import step_state, step_states


def _write(data: dict, out: Optional[str]) -> None:
    text = json.dumps(data, indent=2)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    else:
        print(text)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jarvis_assembly", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check an assembly and print the state after each step")
    c.add_argument("file")
    c.add_argument("--step", type=int, help="only this step")
    c.add_argument("--json", action="store_true", help="print the states as JSON")
    b = sub.add_parser("from-build", help="convert a LEGO build spec (examples/builds) to an assembly")
    b.add_argument("file")
    b.add_argument("--no-baseplate", action="store_true", help="the lowest part rests on the table")
    b.add_argument("--out")
    p = sub.add_parser("plan", help="print the TaskInstructions plan the live loop follows")
    p.add_argument("file")
    p.add_argument("--out")
    g = sub.add_parser("generate", help="have a model design an assembly from a request")
    g.add_argument("prompt", nargs="+")
    g.add_argument("--out")
    g.add_argument("--retries", type=int, default=2)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "from-build":
            from jarvis_vision.models import BuildSpec
            from .lego import from_buildspec
            spec = BuildSpec.from_dict(json.loads(Path(args.file).read_text(encoding="utf-8")))
            _write(from_buildspec(spec, baseplate=not args.no_baseplate).to_dict(), args.out)
            return 0
        if args.cmd == "generate":
            try:
                from dotenv import load_dotenv
                load_dotenv()
            except ImportError:
                pass
            from .api import make_backend
            from .generate import generate_assembly
            result = generate_assembly(" ".join(args.prompt), make_backend(), max_retries=args.retries)
            if not result.fits:
                print(f"not a 3D assembly: {result.reason}", file=sys.stderr)
                return 2
            _write(result.assembly.to_dict(), args.out)
            print(result.report.summary(), file=sys.stderr)
            return 0 if result.report.ok else 1
        assembly = load_assembly(args.file)
    except (AssemblyFormatError, ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "plan":
        _write(to_task_instructions(assembly).to_dict(), args.out)
        return 0
    report = check_assembly(assembly)
    states = [step_state(assembly, args.step)] if args.step else step_states(assembly)
    if args.json:
        print(json.dumps({"report": report.to_dict(), "states": [s.to_dict() for s in states]}, indent=2))
    else:
        print(f"{assembly.name}: {len(assembly.instances)} parts, {len(assembly.joints)} joints, {len(assembly.steps)} steps")
        print(report.summary())
        for s in states:
            print()
            print(f"== Step {s.step}: {s.title} ==")
            print(s.to_prompt_text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
