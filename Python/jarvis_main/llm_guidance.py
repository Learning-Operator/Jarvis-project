# Python/jarvis_main/llm_guidance.py

"""
LLM-based guidance module.

This module is intentionally independent from the vision core to keep the
production code deterministic. The module receives:

- a `VerificationResult` produced by the vision system
- a narration string supplied by the user
- a path to a file with step‑by‑step instructions (JSON)

It formats a prompt to a GPT‑nano model (e.g., gpt-4o-mini) and writes the
human‑readable feedback into a dedicated file. The output file can then be read
by the web interface or any other downstream consumer.

The functions below are fully self‑contained, import only the standard library
and the `openai` library, which the caller should have installed.
"""

import json
import os
import datetime
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import openai

from jarvis_vision.models import VerificationResult


def load_instructions(path: str) -> Dict[int, str]:
    """Load the step‑by‑step instruction mapping from a JSON file.

    The JSON is expected to be a dictionary mapping step numbers
    (as integers or strings that can be converted) to the instruction text.

    If the file does not exist or is invalid, an empty mapping is returned
    and a warning is printed to stderr.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Convert keys to int if possible
        instructions: Dict[int, str] = {}
        for k, v in data.items():
            try:
                key = int(k)
            except ValueError:
                continue
            instructions[key] = str(v)
        return instructions
    except Exception as exc:
        print(f"warning: could not load instructions from {path!r}: {exc}", file=sys.stderr)
        return {}


def build_prompt(
    verification: VerificationResult,
    narration: str,
    instruction: Optional[str] = None,
) -> str:
    """Create a human‑readable prompt to feed into the LLM."""
    status_str = verification.status.value
    error_info = ""
    if verification.errors:
        # Grab the first error for brevity; users can add more if needed
        err = verification.errors[0]
        ct = err.error_type.value
        detail = f" ({err.detail})" if err.detail else ""
        error_info = f"Detected error: {ct}{detail}."
    else:
        error_info = "No errors detected."

    instr_text = f"Instruction for this step: {instruction}." if instruction else ""

    prompt = (
        f"You are a helpful assistant guiding a user who is building a project step‑by‑step.\n"
        f"Build ID: {verification.build_id}\n"
        f"Step: {verification.step}\n"
        f"Status of the current step: {status_str}. {error_info}\n"
        f"{instr_text}\n\n"
        f"The user has narrated: \"{narration}\".\n\n"
        f"Please provide concise, actionable feedback for the user, addressing any issue\n"
        f"reported by the vision system and helping them move to the next step.\n"
        f"Return the feedback as clear, single‑sentence guidance. Do not include any code or extra commentary."
    )
    return prompt


def query_llm(prompt: str, model: str = "gpt-4o-mini") -> str:
    """Send the prompt to the configured LLM and fetch the text response."""
    # Ensure the OpenAI environment variable is set
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
    openai.api_key = openai_api_key

    response = openai.ChatCompletion.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=256,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
    )
    # The API returns a list of choices; we take the first
    text = response.choices[0].message.content.strip()
    return text


def generate_feedback(
    verification: VerificationResult,
    narration: str,
    instructions_path: str = "Python/jarvis_main/step_instructions.json",
    output_path: str = "Python/jarvis_main/feedback.jsonl",
    model: str = "gpt-4o-mini",
) -> None:
    """
    Produce feedback for the current step and write it to a JSON‑lines file.

    Parameters
    ----------
    verification:
        The result obtained from the vision/verifier pipeline.
    narration:
        Free‑form text spoken by the user describing what they are doing.
    instructions_path:
        Path to a JSON file containing the step instructions.
    output_path:
        Path where the feedback will be appended.  Each line is a JSON
        object with metadata and the LLM-generated feedback.
    model:
        The OpenAI model to use (default is a small GPT‑nano model).
    """
    instructions = load_instructions(instructions_path)
    instr_text = instructions.get(verification.step)

    prompt = build_prompt(verification, narration, instr_text)
    feedback = query_llm(prompt, model=model)

    # Structure the JSON line
    entry: Dict[str, Any] = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "build_id": verification.build_id,
        "step": verification.step,
        "status": verification.status.value,
        "feedback": feedback,
    }

    # Append to the file (create if missing)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    # For debugging, also print the feedback
    print(f"[LLM Feedback] {feedback}")


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="LLM guidance for live vision input.")
    parser.add_argument("--verif-file", type=str, required=True,
                        help="Path to a JSON file containing a single VerificationResult object (as exported by jarvis_vision).")
    parser.add_argument("--narration", type=str, required=True,
                        help="Free‑form narration transcribed by the user.")
    parser.add_argument("--instructions", type=str, default="Python/jarvis_main/step_instructions.json",
                        help="Path to the step instruction file.")
    parser.add_argument("--output", type=str, default="Python/jarvis_main/feedback.jsonl",
                        help="Where to write the feedback.")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="OpenAI model to query.")
    args = parser.parse_args()

    try:
        with open(args.verif_file, "r", encoding="utf-8") as f:
            verif_dict = json.load(f)
        # convert to VerificationResult object
        verif_obj = VerificationResult(**verif_dict)
    except Exception as exc:
        print(f"Failed to load verification: {exc}", file=sys.stderr)
        sys.exit(2)

    generate_feedback(verif_obj,
                      args.narration,
                      instructions_path=args.instructions,
                      output_path=args.output,
                      model=args.model)
