import { useEffect, useState } from "react";
import Viewer from "./Viewer.jsx";

function Card({ option, onChoose }) {
  const fits = option.complete ?? true;
  const partsOnly = option.build.domain === "anything";
  return (
    <li className="vp-option">
      {!partsOnly && <Viewer build={option.build} spin interactive={false} label={`Preview of ${option.name}`} />}
      <div className="vp-option-body">
        <h3>{option.name}</h3>
        {option.description && <p>{option.description}</p>}
        {option.scope === "reviewable_draft" && <p className="vp-warn">Guide ready to edit. Only the flagged joins need review; the rest of the plan remains available.</p>}
        {option.scope === "original_partial" && <p className="vp-warn">Partial guide: some parts still have no established connection. This is not a complete assembly plan.</p>}
        {option.scope === "original_guide" && <p className="lede">Original guide from your parts and reference image · no manual lookup.</p>}
        {option.scope === "shown_reference_step" && <p className="lede">Follows the action shown in your reference; this is not the complete build manual.</p>}
        <p className={`vp-fit ${fits ? "yes" : "no"}`}>
          {fits ? (option.photo_guided ? "Listed inventory checked · connections need visual confirmation" : "All listed parts available") : `Missing ${option.missing} part${option.missing === 1 ? "" : "s"}`}
          <span> · {option.parts} parts · {option.build.steps.length} steps</span>
        </p>
        {option.warnings?.length > 0 && <p className="vp-warn">{option.warnings[0]}</p>}
        {partsOnly && (
          <details className="vp-option-parts">
            <summary>Required parts</summary>
            <Viewer build={option.build} label={`Parts for ${option.name}`} />
          </details>
        )}
        <button type="button" className="vp-pick" onClick={() => onChoose(option.build)}>{option.scope === "reviewable_draft" ? "Review and edit guide" : "Build this"}</button>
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
            <input className="vp-part-color" aria-label="Part color" placeholder="Color" value={r.attributes?.color || ""}
                   onChange={(e) => setAttr(i, { color: e.target.value.toLowerCase().replace(/[^a-z0-9]+/g, "_") })} />
            <input aria-label="Part role or landmark" placeholder="Role, e.g. front end" value={r.attributes?.user_role || ""}
                   onChange={(e) => setAttr(i, {user_role:e.target.value})} />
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

export default function Options({ items, domain = "lego", constraints = "", sourcePhoto, partsPhotos = [], referencePhoto, onChoose }) {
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
  const ready = usable.length > 0 && (!solids || usable.every(sized));
  const designInputs = JSON.stringify({ items: usable, domain, constraints, partsViews:partsPhotos.map((f)=>[f.name,f.size,f.lastModified]),
    source: sourcePhoto && [sourcePhoto.name, sourcePhoto.size, sourcePhoto.lastModified],
    reference: referencePhoto && [referencePhoto.name, referencePhoto.size, referencePhoto.lastModified] });

  async function load(generate) {
    setState((s) => ({ ...s, loading: generate ? "design" : "library", error: "" }));
    try {
      const payload = { items: usable, generate, n: referencePhoto ? 1 : 4, domain,
        ...(generate && { constraints }) };
      let body = JSON.stringify(payload);
      let headers = { "Content-Type": "application/json" };
      if (generate && domain === "lego" && sourcePhoto && !sourcePhoto.type.startsWith("video/")) {
        body = new FormData();
        body.append("payload", JSON.stringify(payload));
        body.append("source", sourcePhoto);
        if (referencePhoto) body.append("reference", referencePhoto);
        partsPhotos.forEach((photo)=>body.append("parts",photo));
        headers = {};
      }
      const response = await fetch("/api/vision/options", { method: "POST", headers, body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
      setState((s) => ({
        loading: "", error: "", data,
        design: generate ? { inputs: designInputs, options: data.generated, notes: data.notes } : s.design,
      }));
    } catch (err) {
      setState((s) => ({ ...s, loading: "", error: err.message }));
    }
  }

  const { data, loading, error, design } = state;
  const currentDesign = design?.inputs === designInputs ? design : null;
  const generated = currentDesign?.options || [];
  const notes = currentDesign?.notes || [];
  const fitting = referencePhoto ? [] : data?.library.filter((o) => o.complete) || [];
  const close = referencePhoto ? [] : data?.library.filter((o) => !o.complete && o.missing <= 4) || [];
  return (
    <section>
      <h2>{referencePhoto ? "Build from your parts and reference" : "What can I build?"}</h2>
      <p className="lede">{referencePhoto ? "Jarvis creates its own assembly guide from your current parts and the target appearance in your reference. It does not look up or copy a manual. Inferred connections are identified during guidance." : domain === "objects3d" ? "Jarvis designs a 3D stack-and-balance build from exactly the parts you have, then checks it for overlaps, floating parts and toppling. It models only resting and balancing, not glue, screws or tape." : domain === "anything" ? "Jarvis thinks up projects from exactly the parts you have. Check the list first: ideas are only as good as it. Jarvis checks the listed parts against your inventory. Use Check my work as you go." : "Jarvis looks through saved builds, and can also design new ones from exactly the parts you have."}</p>
      <Fixer rows={rows} setRows={setRows} solids={solids} sizing={sizing} onSize={() => fillSizes(rows)} />
      {sizeNotes.map((n) => <p key={n} className="lede">{n}</p>)}
      <div className="vp-actions" style={{ marginBottom: 18 }}>
        <button type="button" className="vp-go" onClick={() => load(true)} disabled={!!loading || sizing || !ready}>
          {loading === "design" ? "Planning…" : referencePhoto ? "Generate my assembly guide" : "Design something for me"}
        </button>
        {!referencePhoto && domain !== "anything" && domain !== "objects3d" && (
          <button type="button" className="vp-ghost" onClick={() => load(false)} disabled={!!loading || usable.length === 0}>
            {loading === "library" ? "Looking…" : "Show saved builds"}
          </button>
        )}
      </div>
      {loading === "design" && <p className="lede">Generating your guide from the photos. Any disputed joins will be highlighted for review instead of discarding the plan.</p>}
      {error && <div className="vp-error" role="alert"><b>That did not work.</b>{error}</div>}
      {data?.generated?.[0]?.build?.meta?.user_confirmed_facts?.filter((fact) => typeof fact === "string").map((fact) => <p key={fact} className="lede">Confirmed: {fact}</p>)}
      {notes.map((n) => <p key={n} className="lede">{n}</p>)}
      {generated.length > 0 && (
        <>
          <h3 className="vp-group">Designed for your parts</h3>
          <ul className="vp-options">{generated.map((o) => <Card key={o.id} option={o} onChoose={onChoose} />)}</ul>
        </>
      )}
      {data && (fitting.length > 0 || close.length > 0) && (
        <>
          <h3 className="vp-group">Saved builds</h3>
          <ul className="vp-options">{[...fitting, ...close].map((o) => <Card key={o.id} option={o} onChoose={onChoose} />)}</ul>
        </>
      )}
      {data && generated.length === 0 && fitting.length === 0 && close.length === 0 && !notes.length && (
        <p className="lede">No saved build is within a few parts of what you have. Try "Design something for me".</p>
      )}
    </section>
  );
}
