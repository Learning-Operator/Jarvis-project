import { useEffect, useState } from "react";
import Viewer from "./Viewer.jsx";

function Card({ option, kind, onChoose }) {
  const fits = option.complete ?? true;
  return (
    <li className="vp-option">
      <Viewer build={option.build} spin interactive={false} label={`Preview of ${option.name}`} />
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

// Lets the person correct what Jarvis thought it saw before anything is planned from it.
const DIMS_OK = /^\s*[\d.]+\s*[x×]\s*[\d.]+\s*[x×]\s*[\d.]+\s*(cm)?\s*$/i;
const sized = (r) => DIMS_OK.test(r.attributes?.dims_cm || "") && ["box", "cylinder", "sphere"].includes(r.attributes?.shape);

function Fixer({ rows, setRows, solids, sizing, onSize }) {
  const set = (i, patch) => setRows(rows.map((r, k) => (k === i ? { ...r, ...patch } : r)));
  const setAttr = (i, patch) => set(i, { attributes: { ...rows[i].attributes, ...patch } });
  return (
    <details className="vp-fix" open>
      <summary>Is this list right? Fix anything before I plan.</summary>
      <ul>
        {rows.map((r, i) => (
          <li key={i}>
            <input aria-label="Part name" value={r.kind.replace(/_/g, " ")}
                   onChange={(e) => set(i, { kind: e.target.value.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+/, "") })} />
            <button type="button" aria-label="One fewer" onClick={() => set(i, { count: Math.max(1, r.count - 1) })}>−</button>
            <span>{r.count}</span>
            <button type="button" aria-label="One more" onClick={() => set(i, { count: r.count + 1 })}>+</button>
            <button type="button" aria-label="Remove" onClick={() => setRows(rows.filter((_, k) => k !== i))}>Remove</button>
            {solids && (
              <span className="vp-size">
                <select aria-label="Shape" value={r.attributes?.shape || ""} onChange={(e) => setAttr(i, { shape: e.target.value })}>
                  <option value="" disabled>shape</option><option>box</option><option>cylinder</option><option>sphere</option>
                </select>
                <input aria-label="Size in centimetres, length x width x height" placeholder="L x W x H cm" value={r.attributes?.dims_cm || ""}
                       className={sized(r) ? "" : "bad"} onChange={(e) => setAttr(i, { dims_cm: e.target.value })} />
              </span>
            )}
          </li>
        ))}
      </ul>
      <div className="vp-actions" style={{ marginBottom: 0 }}>
        <button type="button" className="vp-ghost" onClick={() => setRows([...rows, { kind: "", attributes: {}, count: 1, confidence: 1 }])}>Add a part</button>
        {solids && <button type="button" className="vp-ghost" disabled={sizing} onClick={onSize}>{sizing ? "Estimating sizes…" : "Estimate missing sizes"}</button>}
      </div>
      {solids && <p className="lede">Sizes are typical sizes, not measurements. Fix any that are off: the 3D model and the balance check use them.</p>}
    </details>
  );
}

export default function Options({ items, domain = "lego", onChoose }) {
  const [state, setState] = useState({ loading: "", error: "", data: null });
  const [rows, setRows] = useState(items);
  const solids = domain === "objects3d";
  const [sizing, setSizing] = useState(false);
  const [sizeNotes, setSizeNotes] = useState([]);

  async function fillSizes(list) {
    setSizing(true);
    setSizeNotes([]);
    try {
      const response = await fetch("/api/vision/dims", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: list.filter((r) => r.kind.trim()) }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
      setRows(data.items);
      setSizeNotes(data.notes || []);
    } catch (err) {
      setSizeNotes([err.message]);
    } finally {
      setSizing(false);
    }
  }

  useEffect(() => {
    setRows(items);
    if (solids && items.length) fillSizes(items);
  }, [items]);                                    // eslint-disable-line react-hooks/exhaustive-deps
  const usable = rows.filter((r) => r.kind.trim());
  const ready = !solids || (usable.length > 0 && usable.every(sized));

  async function load(generate) {
    setState((s) => ({ ...s, loading: generate ? "design" : "library", error: "" }));
    try {
      const response = await fetch("/api/vision/options", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: usable, generate, n: 4, domain }),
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
      <p className="lede">{domain === "objects3d" ? "Jarvis designs a 3D stack-and-balance build from exactly the parts you have, then checks it for overlaps, floating parts and toppling. It models only resting and balancing, not glue, screws or tape." : domain === "anything" ? "Jarvis thinks up projects from exactly the parts you have. Check the list first: ideas are only as good as it. Jarvis confirms you have the parts, but it cannot prove an idea works, so use Check my work as you go." : "Jarvis looks through saved builds, and can also design new ones from exactly the parts you have."}</p>
      <Fixer rows={rows} setRows={setRows} solids={solids} sizing={sizing} onSize={() => fillSizes(rows)} />
      {sizeNotes.map((n) => <p key={n} className="lede">{n}</p>)}
      <div className="vp-actions" style={{ marginBottom: 18 }}>
        <button type="button" className="vp-go" onClick={() => load(true)} disabled={!!loading || sizing || !ready}>
          {loading === "design" ? "Designing…" : "Design something for me"}
        </button>
        {domain !== "anything" && domain !== "objects3d" && (
          <button type="button" className="vp-ghost" onClick={() => load(false)} disabled={!!loading || usable.length === 0}>
            {loading === "library" ? "Looking…" : "Show saved builds"}
          </button>
        )}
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
