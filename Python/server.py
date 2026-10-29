from pathlib import Path
import re

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

#from downloadLegoInstructions import download_instructions

app = Flask(__name__)
CORS(app)

OUT_DIR = Path(__file__).parent / "instructions"

@app.get("/api/builds/<build_id>")
def get_build(build_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", build_id):
        return jsonify({"error": "Invalid build ID"}), 400

    builds_dir = Path(__file__).parent / "examples" / "builds"
    build_file = builds_dir / f"{build_id}.json"

    if not build_file.is_file():
        return jsonify({"error": "Build not found"}), 404

    return send_from_directory(builds_dir, build_file.name)


@app.post("/api/instructions")
def get_instructions():
    payload = request.get_json(silent=True) or {}
    set_id = str(payload.get("setId") or "").strip()
    if not set_id:
        return jsonify({"error": "setId is required"}), 400

    try:
        from downloadLegoInstructions import download_instructions

        paths = download_instructions(set_id, out_dir=str(OUT_DIR))

    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify(
        {
            "setId": set_id,
            "pdfs": [f"/api/pdf/{p.parent.name}/{p.name}" for p in paths],
        }
    )


@app.get("/api/pdf/<set_id>/<filename>")
def serve_pdf(set_id, filename):
    directory = OUT_DIR / set_id
    return send_from_directory(directory, filename, mimetype="application/pdf")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
