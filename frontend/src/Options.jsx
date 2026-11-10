import { useState } from "react";
import BuildViewer from "./BuildViewer.jsx";

function Card({ option, kind, onChoose }) {
  const fits = option.complete ?? true;
  return (
    <li className="vp-option">
      <BuildViewer build={option.build} spin interactive={false} label={`Preview of ${option.name}`} />
      <div className="vp-option-body">
        <h3>{option.name}</h3>
        {option.description && <p>{option.description}</p>}
        <p className={`vp-fit ${fits ? "yes" : "no"}`}>
          {kind === "generated" || fits ? "You have every part" : `Missing ${option.missing} part${option.missing === 1 ? "" : "s"}`}
          <span> · {option.parts} parts · {option.build.steps.length} steps</span>
        </p>
        {option.warnings?.length > 0 && <p className="vp-warn">{option.warnings[0]}</p>}
        <button type="button" className="vp-pick" onClick={() => onChoose(option.build)}>Build this</button>
      </div>
    </li>
  );
}

export default function Options({ items, onChoose }) {
  const [state, setState] = useState({ loading: "", error: "", data: null });

  async function load(generate) {
    setState((s) => ({ ...s, loading: generate ? "design" : "library", error: "" }));
    try {
      const response = await fetch("/api/vision/options", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items, generate, n: 4 }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
      setState((s) => ({ loading: "", error: "", data: generate ? data : { ...data, generated: s.data?.generated || [] } }));
    } catch (err) {
      setState((s) => ({ ...s, loading: "", error: err.message }));
    }
  }

  const { data, loading, error } = state;
  const fitting = data?.library.filter((o) => o.complete) || [];
  const close = data?.library.filter((o) => !o.complete && o.missing <= 4) || [];
  return (
    <section>
      <h2>What can I build?</h2>
      <p className="lede">Jarvis looks through saved builds, and can also design new ones from exactly the parts you have.</p>
      <div className="vp-actions" style={{ marginBottom: 18 }}>
        <button type="button" className="vp-go" onClick={() => load(true)} disabled={!!loading || items.length === 0}>
          {loading === "design" ? "Designing…" : "Design something for me"}
        </button>
        <button type="button" className="vp-ghost" onClick={() => load(false)} disabled={!!loading || items.length === 0}>
          {loading === "library" ? "Looking…" : "Show saved builds"}
        </button>
      </div>
      {loading === "design" && <p className="lede">Asking the model for ideas, then checking each one is really buildable. This can take up to a minute.</p>}
      {error && <div className="vp-error" role="alert"><b>That did not work.</b>{error}</div>}
      {data?.notes.map((n) => <p key={n} className="lede">{n}</p>)}
      {data && data.generated.length > 0 && (
        <>
          <h3 className="vp-group">Designed for your parts</h3>
          <ul className="vp-options">{data.generated.map((o) => <Card key={o.id} option={o} kind="generated" onChoose={onChoose} />)}</ul>
        </>
      )}
      {data && (fitting.length > 0 || close.length > 0) && (
        <>
          <h3 className="vp-group">Saved builds</h3>
          <ul className="vp-options">{[...fitting, ...close].map((o) => <Card key={o.id} option={o} kind="library" onChoose={onChoose} />)}</ul>
        </>
      )}
      {data && data.generated.length === 0 && fitting.length === 0 && close.length === 0 && !data.notes.length && (
        <p className="lede">No saved build is within a few parts of what you have. Try "Design something for me".</p>
      )}
    </section>
  );
}
