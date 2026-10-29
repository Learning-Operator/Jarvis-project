import InstructionViewer from "./components/InstructionViewer";
import { useState } from "react";

export default function App() {
  const [setId, setSetId] = useState("");
  const [pdfs, setPdfs] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [build, setBuild] = useState(null);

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
  async function loadSampleBuild() {
    try {
      setError("");

      const response = await fetch("/api/builds/tiny_tower");

      if (!response.ok) {
        throw new Error("Failed to load sample build");
      }

      const data = await response.json();
      setBuild(data);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div>
      <h1>JARVIS</h1>

      <h2>Step-by-Step LEGO Instructions</h2>

      <button onClick={loadSampleBuild}>
        Load Sample LEGO Tower
      </button>

      {build && <InstructionViewer build={build} />}

      <hr />

      <h2>Find Official LEGO Instructions</h2>

      <form onSubmit={handleSubmit}>
        <input
          type="text"
          value={setId}
          onChange={(event) => setSetId(event.target.value)}
          placeholder="LEGO set ID"
          required
        />

        <button type="submit">Load Instructions</button>
      </form>

      {loading && <p>Downloading instructions...</p>}

      {error && <p>{error}</p>}

      {pdfs.map((src) => (
        <iframe
          key={src}
          src={src}
          title={src}
          width="100%"
          height="900"
        />
      ))}
    </div>
  );
}
