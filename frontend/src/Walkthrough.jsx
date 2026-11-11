import { useState } from "react";
import Viewer from "./Viewer.jsx";
import { paintOf, pretty } from "./paint.js";
import { placeText } from "./describe.js";
import CheckWork from "./CheckWork.jsx";

function grab(adds) {
  const counts = new Map();
  adds.forEach((e) => {
    const k = `${e.attributes?.color || ""}|${e.kind}`;
    counts.set(k, (counts.get(k) || 0) + (Number(e.attributes?.count) || 1));
  });
  return [...counts].map(([k, n]) => { const [color, kind] = k.split("|"); return { color, kind, n }; });
}

export default function Walkthrough({ build, onBack }) {
  const [i, setI] = useState(0);
  const steps = build.steps;
  const step = steps[i];
  const last = i === steps.length - 1;
  return (
    <div className="vp-shell">
      <button type="button" className="vp-back" onClick={onBack}>Back to options</button>
      <header className="vp-head"><h1>{build.name}</h1><p>{steps.length} steps.{build.domain === "breadboard" || build.domain === "anything" ? "" : " Drag the model to look around it."}</p></header>
      <div className="vp-work">
        <div className="vp-stage">
          <div className="vp-frame vp-frame-3d"><Viewer build={build} step={step.index} label={`Model after step ${step.index}`} /></div>
          <p className="vp-caption">{build.domain === "anything" ? "The parts this step uses are outlined. Dashed ones are not in your photo." : "The part added in this step is outlined in amber."}</p>
        </div>
        <div className="vp-col">
          <section>
            <h2>Step {step.index} of {steps.length}</h2>
            <div className="vp-stepbar" role="progressbar" aria-valuemin={1} aria-valuemax={steps.length} aria-valuenow={step.index}>
              <i style={{ width: `${((i + 1) / steps.length) * 100}%` }} />
            </div>
            <p className="vp-instruction">{step.instruction}</p>
            <h3 className="vp-group">Grab</h3>
            <ul className="vp-parts">
              {grab(step.adds).map((g) => (
                <li key={`${g.color}${g.kind}`} className="vp-part" style={{ gridTemplateColumns: "22px 2.4ch 1fr" }}>
                  <span className="vp-dot" style={{ background: paintOf(g.color) || "transparent" }} />
                  <span className="vp-count">{g.n}</span>
                  <span className="n">{pretty(g.kind)}<small>{g.color && pretty(g.color)}</small></span>
                </li>
              ))}
            </ul>
            {build.domain !== "anything" && <h3 className="vp-group">Place</h3>}
            <ul className="vp-place">
              {build.domain !== "anything" && step.adds.map((e, k) => (
                <li key={k}>{placeText(e, build.domain)}</li>
              ))}
            </ul>
            <CheckWork key={step.index} build={build} step={step.index} />
            <div className="vp-actions" style={{ marginTop: 22, marginBottom: 0 }}>
              <button type="button" className="vp-ghost" onClick={() => setI(Math.max(0, i - 1))} disabled={i === 0}>Previous step</button>
              <button type="button" className="vp-go" onClick={() => (last ? onBack() : setI(i + 1))}>{last ? "Finish" : "Next step"}</button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
