import { useState } from "react";
import "./CoachPanel.css";

const RED = { piece_type: "brick_2x4", color: "red", x: 0, y: 0, layer: 0, rotation: 0 };
const BLUE = { piece_type: "brick_2x4", color: "blue", x: 0, y: 0, layer: 3, rotation: 90 };

// Stand-ins for the camera until live detection is connected. Step 2 of tiny_tower.
const SCENES = {
  "Step done correctly": { entities: [RED, BLUE] },
  "Wrong color brick": { entities: [RED, { ...BLUE, color: "green" }] },
  "Brick not placed yet": { entities: [RED] },
  "Hand in the way": { entities: [RED, BLUE], hand_present: true },
};

export default function CoachPanel() {
  const [sceneName, setSceneName] = useState(Object.keys(SCENES)[0]);
  const [narration, setNarration] = useState("");
  const [speak, setSpeak] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault();
    setError("");
    setLoading(true);

    try {
      const response = await fetch("/api/guidance/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          build_id: "tiny_tower",
          step: 2,
          scene: SCENES[sceneName],
          narration,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Failed to get feedback");
      }
      setResult(data);
      if (speak) {
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(data.feedback));
      }
    } catch (err) {
      setResult(null);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="coach">
      <h2>JARVIS coach</h2>
      <form onSubmit={handleSubmit}>
        <label>
          Simulated camera
          <select value={sceneName} onChange={(event) => setSceneName(event.target.value)}>
            {Object.keys(SCENES).map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <label>
          What the user says
          <input
            type="text"
            value={narration}
            onChange={(event) => setNarration(event.target.value)}
            placeholder="Is this the right brick?"
            maxLength={2000}
          />
        </label>
        <label className="coach-speak">
          <input type="checkbox" checked={speak} onChange={(event) => setSpeak(event.target.checked)} />
          Read advice aloud
        </label>
        <button type="submit" disabled={loading}>
          {loading ? "Checking..." : "Ask JARVIS"}
        </button>
      </form>
      {error && <p role="alert">{error}</p>}
      {result && (
        <div className="coach-result" aria-live="polite">
          <span className={`coach-status coach-status-${result.status}`}>{result.status.replace("_", " ")}</span>
          <p>{result.feedback}</p>
          <small>
            Source: {result.source}
            {result.fallback_reason && ` (${result.fallback_reason})`}
          </small>
        </div>
      )}
    </section>
  );
}
