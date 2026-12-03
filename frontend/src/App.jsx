import { useState } from "react";
import VisionPanel from "./VisionPanel.jsx";
import VoiceBar from "./VoiceBar.jsx";
import TaskPlanner from "./TaskPlanner.jsx";
import LivePanel from "./LivePanel.jsx";

export default function App() {
  const [setId, setSetId] = useState("");
  const [pdfs, setPdfs] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [plan, setPlan] = useState(null);
  const [prompt, setPrompt] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    setError("");
    setPdfs([]);
    setLoading(true);

    try {
      const response = await fetch("/api/instructions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ setId }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Failed to download instructions");
      }
      setPdfs(data.pdfs);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <VoiceBar />
      <VisionPanel />
      <div className="vp-shell" style={{ paddingTop: 0 }}>
        <details className="vp-instructions">
          <summary>Download LEGO instructions</summary>
          <form onSubmit={handleSubmit}>
            <input
              type="text"
              value={setId}
              onChange={(event) => setSetId(event.target.value)}
              placeholder="LEGO set ID"
              required
            />
            <button type="submit">Load instructions</button>
          </form>
          {loading && <p>Downloading instructions...</p>}
          {error && <p>{error}</p>}
          {pdfs.map((src) => (
            <iframe key={src} src={src} title={src} width="100%" height="900" />
          ))}
        </details>
      </div>
      <TaskPlanner task={prompt} onPlan={setPlan} renderFooter={(plannerStatus) => (
        <>
          {plan && !plan.needs_clarification && (
            <LivePanel key={`${plan.title}|${plan.meta?.generated_at || ""}`} plan={plan} />
          )}
          <footer className="vp-shell" style={{ paddingTop: 0 }}>
            <details className="vp-instructions">
              <summary>Download LEGO instructions</summary>
              <form onSubmit={handleSubmit}>
                <input
                  type="text"
                  value={setId}
                  onChange={(event) => setSetId(event.target.value)}
                  placeholder="LEGO set ID"
                  required
                />
                <button type="submit">Load instructions</button>
              </form>
              {loading && <p>Downloading instructions...</p>}
              {error && <p>{error}</p>}
              {pdfs.map((src) => (
                <iframe key={src} src={src} title={src} width="100%" height="900" />
              ))}
            </details>
            <div style={{ marginTop: 12 }}>{plannerStatus}</div>
          </footer>
        </>
      )}>
        {({ planTask, planning, checkingPlanner, cancelPlan, savedExamples }) => (
          <VisionPanel constraints={prompt} onPromptChange={setPrompt}
                       onPlanTask={planTask} planning={planning} checkingPlanner={checkingPlanner} onCancelPlan={cancelPlan}
                       savedExamples={savedExamples} />
        )}
      </TaskPlanner>
    </div>
  );
}
