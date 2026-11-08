# Python/jarvis_vision/llm_guidance.py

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
from enum import Enum
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import openai


class FeedbackMode(str, Enum):
    VISION = "vision"
    AUDIO = "audio"
    COMBINED = "combined"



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
    verification: Optional[VerificationResult],
    narration: str,
    instruction: Optional[str] = None,
    mode: str = FeedbackMode.COMBINED,
) -> str:
    """Create a human‑readable prompt to feed into the LLM."""
    if isinstance(mode, str):
        mode = FeedbackMode(mode)
    # Prepare narration part only for audio / combined modes
    narration_part = f"The user has narrated: \"{narration}\"." if narration else ""
    if mode == FeedbackMode.VISION:
        # Vision‑only: ignore narration
        if verification is None:
            raise ValueError("Vision mode requires a verification result")
        status_str = verification.status.value
        error_info = ""
        if verification.errors:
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
            f"Please provide concise, actionable feedback for the user, addressing any issue\n"
            f"reported by the vision system and helping them move to the next step.\n"
            f"Return the feedback as clear, single‑sentence guidance. Do not include any code or extra commentary."
        )
        return prompt
    elif mode == FeedbackMode.AUDIO:
        # Audio‑only: no verification data
        prompt = (
            f"You are a helpful assistant guiding a user who is building a project step‑by‑step.\n"
            f"Status of the current step: unknown (no visual data).\n\n"
            f"{narration_part}\n\n"
            f"Please provide concise, actionable feedback for the user."
        )
        return prompt
    else:  # COMBINED
        if verification is None:
            raise ValueError("Combined mode requires a verification result")
        status_str = verification.status.value
        error_info = ""
        if verification.errors:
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
            f"{narration_part}\n\n"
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
    verification: Optional[VerificationResult],
    narration: str,
    instructions_path: str = "Python/jarvis_vision/step_instructions.json",
    output_path: str = "Python/jarvis_vision/feedback.jsonl",
    model: str = "gpt-4o-mini",
    mode: str = FeedbackMode.COMBINED,
) -> None:
    """
    Produce feedback for the current step and write it to a JSON‑lines file.

    Parameters
    ----------
    verification:
        The result obtained from the vision/verifier pipeline.  For audio‑only mode this
        can be ``None``.
    narration:
        Free‑form text spoken by the user describing what they are doing.
    instructions_path:
        Path to a JSON file containing the step instructions.
    output_path:
        Path where the feedback will be appended.  Each line is a JSON
        object with metadata and the LLM‑generated feedback.
    model:
        The OpenAI model to use (default is a small GPT‑nano model).
    mode:
        One of ``'vision'``, ``'audio'``, or ``'combined'``.  When mode is
        ``'audio'`` the *verification* argument may be omitted.
    """
    if isinstance(mode, str):
        mode = FeedbackMode(mode)
    instructions = load_instructions(instructions_path)
    instr_text = instructions.get(verification.step) if verification else None

    prompt = build_prompt(verification, narration, instr_text, mode=mode)
    feedback = query_llm(prompt, model=model)

    # Structure the JSON line
    entry: Dict[str, Any] = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "build_id": verification.build_id if verification else None,
        "step": verification.step if verification else None,
        "status": verification.status.value if verification else None,
        "feedback": feedback,
    }

    # Append to the file (create if missing)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    # For debugging, also print the feedback
    print(f"[LLM Feedback] {feedback}")


def audio_feedback_loop(
    verification: Optional[VerificationResult],
    audio_jsonl_path: str,
    instructions_path: str = "Python/jarvis_vision/step_instructions.json",
    output_path: str = "Python/jarvis_vision/feedback.jsonl",
    model: str = "gpt-4o-mini",
    mode: str = FeedbackMode.COMBINED,
) -> None:
    """
    Run a simple loop that reads each transcription from the JSON‑lines file produced
    by AudioNarration and produces LLM feedback using the selected mode.

    Parameters
    ----------
    verification
        Current verification result (may be None for audio‑only mode).
    audio_jsonl_path
        Path to the JSON‑lines file that AudioNarration writes.
    instructions_path
        Path to the step instruction file.
    output_path
        Where to write the LLM feedback.
    model
        OpenAI model to query.
    mode
        One of 'vision', 'audio', or 'combined'.
    """
    import json
    with open(audio_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            narration = data.get("text", "")
            # Generate feedback for each transcription
            generate_feedback(
                verification,
                narration,
                instructions_path=instructions_path,
                output_path=output_path,
                model=model,
                mode=mode,
            )

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="LLM guidance for live vision input.")
    parser.add_argument("--verif-file", type=str, required=True,
                        help="Path to a JSON file containing a single VerificationResult object (as exported by jarvis_vision).")
    parser.add_argument("--narration", type=str, required=True,
                        help="Free‑form narration transcribed by the user.")
    parser.add_argument("--instructions", type=str, default="Python/jarvis_vision/step_instructions.json",
                        help="Path to the step instruction file.")
    parser.add_argument("--output", type=str, default="Python/jarvis_vision/feedback.jsonl",
                        help="Where to write the feedback.")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="OpenAI model to query.")
    parser.add_argument("--mode", type=str, default="combined", choices=["vision", "audio", "combined"],
                        help="Feedback mode: vision, audio, or combined.")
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
                      model=args.model,
                      mode=args.mode)
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="LLM guidance for live vision input.")
    parser.add_argument("--verif-file", type=str, required=True,
                        help="Path to a JSON file containing a single VerificationResult object (as exported by jarvis_vision).")
    parser.add_argument("--narration", type=str, required=True,
                        help="Free‑form narration transcribed by the user.")
    parser.add_argument("--instructions", type=str, default="Python/jarvis_vision/step_instructions.json",
                        help="Path to the step instruction file.")
    parser.add_argument("--output", type=str, default="Python/jarvis_vision/feedback.jsonl",
                        help="Where to write the feedback.")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="OpenAI model to query.")
    parser.add_argument("--mode", type=str, default="combined", choices=["vision", "audio", "combined"],
                        help="Feedback mode: vision, audio, or combined.")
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
                      model=args.model,
                      mode=args.mode)
