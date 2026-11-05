from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from flask_cors import CORS

from downloadLegoInstructions import download_instructions, is_valid_set_id
from jarvis_vision.api import vision_bp
from jarvis_vision.guidance_api import guidance_bp

app = Flask(__name__)
# Only the local frontend: any other website could otherwise spend our API quota.
CORS(app, origins=["http://localhost:5173", "http://127.0.0.1:5173"])
app.register_blueprint(vision_bp)
app.register_blueprint(guidance_bp)

OUT_DIR = Path(__file__).parent / "instructions"


@app.post("/api/instructions")
def get_instructions():
    payload = request.get_json(silent=True) or {}
    set_id = str(payload.get("setId") or "").strip()
    if not set_id:
        return jsonify({"error": "setId is required"}), 400
    if not is_valid_set_id(set_id):
        return jsonify({"error": "invalid setId"}), 400

    try:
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
    if not is_valid_set_id(set_id):
        abort(404)
    directory = OUT_DIR / set_id
    return send_from_directory(directory, filename, mimetype="application/pdf")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
