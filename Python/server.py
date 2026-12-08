import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from dotenv import load_dotenv
from flask_cors import CORS

from downloadLegoInstructions import download_instructions
from jarvis_vision.api import vision_bp
from jarvis_audio.api import audio_bp
from jarvis_instructions.api import instructions_bp
from jarvis_loop.api import loop_bp
from jarvis_assembly.api import assembly_bp
from jarvis_circuit.api import circuit_bp

load_dotenv()  # reads GEMINI_API_KEY from the project .env

app = Flask(__name__)
CORS(app)
app.register_blueprint(vision_bp)
app.register_blueprint(audio_bp)
app.register_blueprint(instructions_bp)
app.register_blueprint(loop_bp)
app.register_blueprint(assembly_bp)
app.register_blueprint(circuit_bp)

OUT_DIR = Path(__file__).parent / "instructions"


@app.post("/api/instructions")
def get_instructions():
    payload = request.get_json(silent=True) or {}
    set_id = str(payload.get("setId") or "").strip()
    if not set_id:
        return jsonify({"error": "setId is required"}), 400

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
    directory = OUT_DIR / set_id
    return send_from_directory(directory, filename, mimetype="application/pdf")


if __name__ == "__main__":
    from jarvis_audio.tts import warm_up
    warm_up()
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5055")))
