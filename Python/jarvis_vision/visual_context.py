"""Private local reference assets, addressed by content hash; no image blobs in saved JSON."""
import hashlib
import os
import re
from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parents[3] / ".cache" / "jarvis" / "visual-context"
ROLES = ("ORIGINAL WORKSPACE AND PARTS: historical identity reference, not current progress",
         "USER TARGET APPEARANCE: visual goal, not proof of a completed step or an official sequence")

def save_visual_context(images):
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    assets = []
    for index, (data, mime) in enumerate(images[:13]):
        if mime != "image/jpeg" or not data.startswith(b"\xff\xd8"):
            raise ValueError("Reference assets must be normalized JPEG images")
        key = hashlib.sha256(data).hexdigest()
        path = ASSET_DIR / (key + ".jpg")
        if not path.exists():
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "wb") as file: file.write(data)
        assets.append({"id": key, "label": ROLES[index] if index<2 else "ADDITIONAL ORIGINAL PARTS VIEW: identity and joint evidence, not current progress"})
    return assets


def load_visual_context(meta):
    assets = meta.get("visual_context") or []
    images = []
    for index, asset in enumerate(assets[:13]):
        if not isinstance(asset, dict) or not re.fullmatch(r"[a-f0-9]{64}", str(asset.get("id", ""))): continue
        path = ASSET_DIR / (asset["id"] + ".jpg")
        try:
            if path.stat().st_size > 8 * 1024 * 1024: continue
            data = path.read_bytes()
        except OSError: continue
        images.append({"data":data,"mime":"image/jpeg","label":ROLES[index] if index<2 else "ADDITIONAL ORIGINAL PARTS VIEW: identity and joint evidence, not current progress"})
    return images
