import { useEffect, useMemo, useRef, useState } from "react";
import "./vision.css";
import { paintOf, pretty } from "./paint.js";
import Options from "./Options.jsx";
import Walkthrough from "./Walkthrough.jsx";

const DOMAINS = [{ id: "objects3d", label: "Anything: 3D build (stack & balance)" }, { id: "anything", label: "Anything: ideas with text steps" }, { id: "lego", label: "LEGO" }, { id: "breadboard", label: "Electronics (breadboard)" }];

const keyOf = (kind, attrs) =>
  `${kind}|${Object.entries(attrs || {}).sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => `${k}=${v}`).join(",")}`;
const detailOf = (attrs) =>
  Object.entries(attrs || {}).filter(([k]) => k !== "color").map(([, v]) => String(v).replace(/_/g, " ")).join(", ");
const nameOf = (item) => {
  const color = item.attributes?.color;
  return `${color ? `${pretty(color)} ` : ""}${pretty(item.kind)}`;
};

function useObjectUrl(file) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    if (!file) { setUrl(""); return undefined; }
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  return url;
}

function Drop({ title, hint, file, onFile, onFiles }) {
  const input = useRef(null);
  const [over, setOver] = useState(false);
  const url = useObjectUrl(file);
  const isVideo = file?.type?.startsWith("video/");
  const take = (f) => { if (f) onFile(f); };
  return (
    <div style={{ position: "relative" }}>
      <button
        type="button"
        className={`vp-drop${over ? " over" : ""}${file ? " filled" : ""}`}
        onClick={() => input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); onFiles ? onFiles(Array.from(e.dataTransfer.files)) : take(e.dataTransfer.files[0]); }}
      >
        {file && url && !isVideo ? <img className="vp-thumb" src={url} alt="" />
          : <span className="vp-thumb empty" aria-hidden="true">{isVideo ? "▶" : "+"}</span>}
        <span>
          <strong>{title}</strong>
          <span className="sub">{file ? file.name : hint}</span>
        </span>
      </button>
      {file && <button type="button" className="vp-clear" onClick={() => onFile(null)} aria-label={`Remove ${title}`}>Remove</button>}
      <input ref={input} type="file" accept="image/*,video/*" multiple={Boolean(onFiles)} hidden onChange={(e) => { onFiles ? onFiles(Array.from(e.target.files)) : take(e.target.files[0]); e.target.value = ""; }} />
    </div>
  );
}

function Trace({ steps, shown, loading }) {
  return (
    <ol className="vp-trace">
      {steps.map((s, i) => (
        <li key={s.id} className={i < shown ? "done" : i === shown && loading ? "live" : ""}>
          <div className="t"><span>{s.title}</span>{s.ms != null && <span className="ms">{s.ms < 100 ? "under 0.1 s" : `${(s.ms / 1000).toFixed(1)} s`}</span>}</div>
          <div className="d">{s.detail}</div>
        </li>
      ))}
    </ol>
  );
}

function Ledger({ cls, title, lines, empty }) {
  if (!lines.length && !empty) return null;
  return (
    <div className={`vp-ledger ${cls}`}>
      <h3>{title}</h3>
      <ul>
        {lines.length === 0 && <li><small style={{ marginLeft: 0 }}>{empty}</small></li>}
        {lines.map((l) => (
          <li key={keyOf(l.kind, l.attributes)}>
            <span className="q">{l.q}</span>
            <span>{nameOf(l)}</span>
            {l.note && <small>{l.note}</small>}
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function VisionPanel({ onContextChange, constraints, onPromptChange, onPlanTask, planning, checkingPlanner, onCancelPlan, savedExamples, onProjectReady }) {
  const [pile, setPile] = useState(null);
  const [partsPhotos,setPartsPhotos] = useState([]);
  const [target, setTarget] = useState(null);
  const [builds, setBuilds] = useState([]);
  const [buildId, setBuildId] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [shown, setShown] = useState(0);
  const [hot, setHot] = useState("");
  const [chosen, setChosen] = useState(null);
  const [domain, setDomain] = useState("objects3d");
  const pileUrl = useObjectUrl(pile);
  const pileIsVideo = pile?.type?.startsWith("video/");

  useEffect(() => {
    fetch("/api/vision/builds").then((r) => (r.ok ? r.json() : [])).then(setBuilds).catch(() => {});
  }, []);

  useEffect(() => {
    onContextChange?.({ available_parts: result?.items || [], constraints: constraints?.trim() ? [constraints.trim()] : [],
      camera_observations: result?.items ? [{ items: result.items, domain: result.domain || domain }] : [] });
  }, [result, constraints, domain, onContextChange]);

  // Replay the real steps one by one so the person can follow what happened.
  const traceLen = result?.trace?.length || 0;
  useEffect(() => {
    if (!result) return undefined;
    setShown(0);
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduce) { setShown(traceLen); return undefined; }
    const id = setInterval(() => setShown((n) => { if (n >= traceLen) { clearInterval(id); return n; } return n + 1; }), 420);
    return () => clearInterval(id);
  }, [result, traceLen]);

  async function run(event) {
    event.preventDefault();
    if (loading || planning) return;
    if (!pile) {
      if (constraints.trim()) onPlanTask(constraints.trim());
      return;
    }
    setError(""); setResult(null); setLoading(true);
    try {
      const form = new FormData();
      form.append("file", pile);
      partsPhotos.forEach((photo)=>form.append("parts",photo));
      if (target) { form.append("target", target); form.append("target_role", "reference"); }
      else if (buildId) form.append("build_id", buildId);
      if (!buildId || target) form.append("domain", domain);
      const response = await fetch("/api/vision/recognize", { method: "POST", body: form });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
      setResult(data);
    } catch (err) {
      setError(err.message === "Failed to fetch" ? "Could not reach the server. Check that it is running (python3 server.py)." : err.message);
    } finally {
      setLoading(false);
    }
  }

  const boxes = useMemo(
    () => (result?.sightings || []).filter((s) => s.frame === 0 && s.box && !pileIsVideo),
    [result, pileIsVideo],
  );
  const cmp = result?.comparison;
  const totalParts = (result?.items || []).reduce((n, i) => n + i.count, 0);
  const buildName = builds.find((b) => b.id === buildId)?.name;

  if (chosen) {
    return <Walkthrough build={chosen} onPrepareProject={onProjectReady ? (plan) => {setChosen(null);onProjectReady(plan);} : undefined} photoUrl={pileIsVideo ? "" : pileUrl} sightings={boxes}
                        onBack={() => setChosen(null)} />;
  }

  const loadingSteps = [
    { id: "a", title: "Sending your photo", detail: "" },
    { id: "b", title: "Asking the vision model what it sees", detail: "This can take a few seconds, longer if the model is busy." },
  ];

  return (
    <div className="vp-shell vp-home">
      <header className="vp-head">
        <h1>What do you want to build or do?</h1>
      </header>

      <form className="vp-intake" onSubmit={run}>
        <label className="vp-project-field">
          Project prompt
          <textarea rows={3} maxLength={1000} value={constraints}
                    placeholder="A small desk organizer I can make without glue."
                    onChange={(event) => onPromptChange(event.target.value)} disabled={planning || loading} />
        </label>
        <div className="vp-uploads">
          <Drop title="Your parts" hint="Drop or select multiple photos of your parts" file={pile}
            onFile={(file)=>{if (!loading && !planning) {setPile(file || partsPhotos[0] || null);if (!file) setPartsPhotos((photos)=>photos.slice(1));setResult(null);}}}
            onFiles={(files)=>{
              if (loading || planning || !files.length) return;
              const selected=files.filter((f)=>f.type.startsWith("image/") || (!pile && files.length===1 && f.type.startsWith("video/")));
              const existing=[...(pile ? [pile] : []),...partsPhotos];
              const keys=new Set(existing.map((f)=>`${f.name}:${f.size}:${f.lastModified}`));
              const combined=[...existing,...selected.filter((f)=>{const key=`${f.name}:${f.size}:${f.lastModified}`;if (keys.has(key)) return false;keys.add(key);return true;})];
              if (combined.length>12) {setError("Choose up to 12 parts photos per scan.");return;}
              setPile(combined[0] || null);setPartsPhotos(combined.slice(1));setResult(null);
            }} />
          <Drop title="Reference build" hint="Optional photo of what you’re building" file={target} onFile={setTarget} />
        </div>
        {partsPhotos.length>0 && <div className="vp-uploads">
          {partsPhotos.map((photo,index)=><Drop key={`${photo.name}-${index}`} title={`Parts photo ${index+2}`} file={photo}
            onFile={(file)=>{if (loading || planning) return;setPartsPhotos((photos)=>file ? photos.map((p,i)=>i===index?file:p) : photos.filter((_,i)=>i!==index));setResult(null);}} />)}
        </div>}
        <div className="vp-intake-footer">
          <label className="vp-build">
            Build type
            <select value={domain} onChange={(e) => setDomain(e.target.value)}>
              {DOMAINS.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
            </select>
          </label>
          <label className="vp-build">
            Compare with a saved build
            <select value={buildId} onChange={(e) => setBuildId(e.target.value)} disabled={!!target || builds.length === 0}>
              <option value="">None</option>
              {builds.map((b) => <option key={b.id} value={b.id}>{b.name} ({b.parts} parts)</option>)}
            </select>
          </label>
          <button className="vp-go" type="submit" disabled={loading || planning || (!pile && !constraints.trim())}>
            {loading ? "Scanning…" : checkingPlanner ? "Checking…" : planning ? "Planning…" : pile ? "Scan for build ideas" : "Generate plan"}
          </button>
          {planning && <button className="vp-ghost" type="button" onClick={onCancelPlan}>Cancel</button>}
        </div>
      </form>
      {savedExamples}

      {error && <div className="vp-error" role="alert"><b>That did not work.</b>{error}</div>}

      {(loading || result) && (
        <div className="vp-work" aria-live="polite">
          <div className="vp-stage">
            <div className="vp-frame">
              {pileIsVideo ? <video src={pileUrl} controls muted /> : <img src={pileUrl} alt="Your parts, with each recognized part outlined" />}
              {boxes.map((s, i) => {
                const k = keyOf(s.kind, s.attributes);
                const [y0, x0, y1, x1] = s.box;
                return (
                  <div
                    key={i}
                    className={`vp-box${y0 < 0.07 ? " flip" : ""}${hot === k ? " hot" : ""}${hot && hot !== k ? " dim" : ""}`}
                    style={{ top: `${y0 * 100}%`, left: `${x0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`, animationDelay: `${i * 45}ms` }}
                    onMouseEnter={() => setHot(k)}
                    onMouseLeave={() => setHot("")}
                  >
                    <span>{nameOf(s)}</span>
                  </div>
                );
              })}
              {loading && <div className="vp-scan" />}
            </div>
            {result && <p className="vp-caption">{pileIsVideo ? "Counts are the median across frames of the video." : `${boxes.length} parts outlined. Hover a part here or in the list to match them up.`}</p>}
          </div>

          <div className="vp-col">
            {loading ? (
              <section>
                <h2>Scanning your parts</h2>
                <Trace steps={loadingSteps} shown={1} loading />
              </section>
            ) : result && (
              <details className="vp-scan-details">
                <summary>Scan details</summary>
                <Trace steps={result.trace} shown={shown} loading={shown < traceLen} />
              </details>
            )}

            {result && (
              <>
                <section>
                  <h2>What I found</h2>
                  {result.hand_present && <p className="vp-hand">A hand was in the picture, so some counts may be off.</p>}
                  {result.items.length === 0 ? (
                    <p className="lede">Nothing I could identify with enough confidence. Try a closer, brighter photo on a plain surface.</p>
                  ) : (
                    <ul className="vp-parts">
                      {result.items.map((i) => {
                        const k = keyOf(i.kind, i.attributes);
                        const paint = paintOf(i.attributes?.color);
                        const detail = detailOf(i.attributes);
                        return (
                          <li key={k} className={`vp-part${hot === k ? " hot" : ""}`} onMouseEnter={() => setHot(k)} onMouseLeave={() => setHot("")}>
                            <span className="vp-dot" style={{ background: paint || "transparent" }} title={i.attributes?.color || ""} />
                            <span className="vp-count">{i.count}</span>
                            <span className="n">{pretty(i.kind)}<small>{[i.attributes?.color && pretty(i.attributes.color), detail].filter(Boolean).join(", ")}</small></span>
                            <span className={`vp-conf${i.confidence < 0.75 ? " low" : ""}`} title={`${Math.round(i.confidence * 100)}% sure`}><i style={{ width: `${Math.round(i.confidence * 100)}%` }} /></span>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                  <p className="vp-total">{totalParts} visible items in {result.items.length} groups, including assembled sections. Bars show identification confidence, not verified dimensions or connections.</p>
                </section>

                <Options items={result.items} domain={result.domain || domain} constraints={constraints.trim()} sourcePhoto={pile} partsPhotos={partsPhotos} referencePhoto={target} onChoose={setChosen} />

                {cmp && (
                  <section>
                    <h2>{cmp.complete ? "You have what you need" : "What is missing"}</h2>
                    <p className="lede">
                      {result.need_source === "target"
                        ? "Compared with the parts visible in your photo of the finished build. Parts hidden inside it cannot be seen, so treat this as a minimum."
                        : `Compared with ${buildName || "the saved build"}.`}
                    </p>
                    {cmp.complete && <p className="vp-done">Every part is here.</p>}
                    <div className="vp-ledgers">
                      <Ledger cls="missing" title="Missing" lines={cmp.missing.map((l) => ({ ...l, q: l.need - l.have, note: `need ${l.need}, have ${l.have}` }))} />
                      <Ledger cls="have" title="Have enough" lines={cmp.ok.map((l) => ({ ...l, q: l.need }))} />
                      <Ledger cls="extra" title="Not needed" lines={cmp.extra.map((l) => ({ ...l, q: l.have }))} />
                    </div>
                    {cmp.substitutes.length > 0 && (
                      <ul className="vp-subs">{cmp.substitutes.map((s) => <li key={s}>{s}.</li>)}</ul>
                    )}
                  </section>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
