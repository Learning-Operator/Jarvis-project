"""Pull evenly spaced still frames out of a video (needs ffmpeg on the machine)."""
from __future__ import annotations

import shutil
import subprocess
from typing import List

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".gif", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
        ".heic": "image/heic", ".gif": "image/gif", ".bmp": "image/bmp"}


class VideoError(RuntimeError):
    pass


def duration_seconds(path: str) -> float:
    if not shutil.which("ffprobe"):
        raise VideoError("ffmpeg is not installed (try: brew install ffmpeg)")
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise VideoError(f"could not read the video: {out.stderr.strip()[:200]}") from None


def sample_frames(path: str, n: int = 6, max_side: int = 1280) -> List[bytes]:
    """n JPEG frames taken at the middle of n equal slices of the video."""
    total = duration_seconds(path)
    frames: List[bytes] = []
    for i in range(n):
        t = total * (i + 0.5) / n
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
             "-vf", f"scale='min({max_side},iw)':-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
            capture_output=True)
        if out.returncode == 0 and out.stdout:
            frames.append(out.stdout)
    if not frames:
        raise VideoError("no frames could be read from the video")
    return frames
