import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

API_URL = "https://brickset.com/api/v3.asmx/getInstructions2"
_SET_ID = re.compile(r"^[A-Za-z0-9]+(-\d+)?$")


def is_valid_set_id(set_id: str) -> bool:
    """Set ids become directory names, so reject anything that could leave out_dir."""
    return bool(_SET_ID.match(set_id))


def _brickset_key() -> str:
    # Ertan has api key until we set up gh workflow
    key = os.environ.get("BRICKSET_API_KEY") or os.environ.get("BRICKSET_KEY")
    if not key:
        raise RuntimeError("BRICKSET_API_KEY is not set. Add it to the project .env file.")
    return key


def normalize_set_id(set_id: str) -> str:
    """Brickset expects '75192-1'; users usually type '75192'."""
    set_id = set_id.strip()
    return set_id if re.search(r"-\d+$", set_id) else f"{set_id}-1"


def find_instruction_urls(set_id: str) -> list[dict]:
    try:
        resp = requests.get(
            API_URL,
            params={"apiKey": _brickset_key(), "setNumber": normalize_set_id(set_id)},
            timeout=15,
        )
        resp.raise_for_status()
    except requests.RequestException:
        # The exception text contains the request URL, which contains the API key.
        raise RuntimeError("Could not reach Brickset") from None
    data = resp.json()
    if data.get("status") != "success":
        raise RuntimeError(f"Brickset error: {data}")
    return data.get("instructions", [])


def download_instructions(set_id: str, out_dir: str = "instructions") -> list[Path]:
    """Download all instruction PDFs for a set and return their local paths."""
    if not is_valid_set_id(set_id):
        raise ValueError(f"Invalid set id: {set_id!r}")
    out = Path(out_dir) / set_id
    out.mkdir(parents=True, exist_ok=True)

    instructions = find_instruction_urls(set_id)
    if not instructions:
        raise FileNotFoundError(f"No instructions found for set {set_id}")

    paths = []
    for i, item in enumerate(instructions, start=1):
        url = item["URL"]
        dest = out / f"{set_id}_book{i}.pdf"
        if not dest.exists():  # simple cache
            # Write to a temp name first so a failed download is never cached as complete.
            tmp = dest.with_suffix(".part")
            with requests.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
            os.replace(tmp, dest)
        paths.append(dest)
    return paths


if __name__ == "__main__":
    for p in download_instructions("75192"):
        print(p.resolve())
