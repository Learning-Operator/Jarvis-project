import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Ertan has api key until we set up gh workflow
BRICKSET_KEY = os.environ.get("BRICKSET_API_KEY") or os.environ.get("BRICKSET_KEY")

API_URL = "https://brickset.com/api/v3.asmx/getInstructions2"


def normalize_set_id(set_id: str) -> str:
    """Brickset expects '75192-1'; users usually type '75192'."""
    set_id = set_id.strip()
    return set_id if re.search(r"-\d+$", set_id) else f"{set_id}-1"


def find_instruction_urls(set_id: str) -> list[dict]:
    if not BRICKSET_KEY:
        raise RuntimeError("BRICKSET_API_KEY is not set. Add it to the project .env file.")
    try:
        resp = requests.get(
            API_URL,
            params={"apiKey": BRICKSET_KEY, "setNumber": normalize_set_id(set_id)},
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
            with requests.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
        paths.append(dest)
    return paths


if __name__ == "__main__":
    for p in download_instructions("75192"):
        print(p.resolve())
