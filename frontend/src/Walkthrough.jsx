import { stepFitNote } from "./live.js";
import GuideEditor from "./GuideEditor.jsx";
import { useMemo, useState } from "react";
import Viewer from "./Viewer.jsx";
import { pretty } from "./paint.js";
import { partName, placeText } from "./describe.js";
import CheckWork from "./CheckWork.jsx";
import LivePanel from "./LivePanel.jsx";
import { planFromBuild } from "./live.js";

const readableInstruction = (instruction) =>
  instruction.replace(/\b[a-z0-9]+(?:_[a-z0-9]+)+\b/gi, (identifier) => identifier.replaceAll("_", " "));

export default function Walkthrough({ build: initialBuild, onBack, photoUrl, sightings = [], onPrepareProject }) {
  const [build, setBuild] = useState(() => ({...initialBuild, meta:{...initialBuild.meta, project_id:initialBuild.meta?.project_id || crypto.randomUUID()}}));
  const [revision, setRevision] = useState(0);
  const [revisedPlan, setRevisedPlan] = useState(null);
  const basePlan = useMemo(() => planFromBuild(build), [build]);
  const livePlan = revisedPlan || basePlan;
  const [i, setI] = useState(0);
  const [before, setBefore] = useState(false);
  const steps = build.steps;
  const step = steps[i];
  const instruction = readableInstruction(step.instruction).trim();
  const tipStart = instruction.indexOf(" Tip: ");
  const action = tipStart < 0 ? instruction : instruction.slice(0, tipStart);
  const tip = tipStart < 0 ? "" : instruction.slice(tipStart + " Tip: ".length);
  const previous = steps[i - 1];
  const last = i === steps.length - 1;
  const general = build.domain === "anything";
  const showBefore = before && previous;
  const highlights = general && photoUrl ? sightings.filter((sighting) =>
    step.adds.some((part) => part.kind === sighting.kind && !part.attributes?.extra &&
      ["color", "size", "material"].every((key) =>
        !part.attributes?.[key] || part.attributes[key] === sighting.attributes?.[key]))) : [];

  const showPhoto = general && !!photoUrl;
  const hasPreview = !general || showPhoto;

  function goTo(index) {
    setI(index);
    setBefore(false);
  }

  return (
    <div className="vp-shell vp-assembly">
      <button type="button" className="vp-back" onClick={onBack}>‹ Back to options</button>
      <header className="vp-head"><h1>{build.name}</h1></header>
      {build.meta?.guide_status === "partial" && <p className="vp-warn">Partial guide: {build.meta.unassigned_parts?.reduce((n,part) => n+part.count,0) || "Some"} scanned parts still have no established placement. This is not the complete target assembly.</p>}
      <GuideEditor guide={build} onSave={(updated)=>{setRevisedPlan(null);setBuild(updated);setRevision((value)=>value+1);}} />
      {onPrepareProject && <div className="vp-actions"><button type="button" className="vp-go" onClick={() => onPrepareProject(livePlan)}>Save guide to Live</button></div>}
      <div className={hasPreview ? "vp-work" : "vp-work vp-work-directions"}>
        {hasPreview && <div className="vp-stage vp-assembly-stage">
          <div className="vp-stage-tools">
            <span>{showPhoto ? "Parts in your photo" : "Assembly preview"}</span>
            {!general && previous && (
              <div className="vp-stage-switch" data-before={!!showBefore} role="group" aria-label="Assembly preview state">
                <button type="button" aria-pressed={!!showBefore} onClick={() => setBefore(true)}>Before</button>
                <button type="button" aria-pressed={!showBefore} onClick={() => setBefore(false)}>After</button>
              </div>
            )}
          </div>
          {showPhoto ? (
            <div className="vp-frame vp-assembly-photo">
              <img src={photoUrl} alt={highlights.length ? "Parts photo with matching parts outlined" : "Original parts photo"} />
              {highlights.map(({ box: [y0, x0, y1, x1], kind }, index) => (
                <div key={index} className="vp-box hot"
                     style={{ top: y0 * 100 + "%", left: x0 * 100 + "%", width: (x1 - x0) * 100 + "%", height: (y1 - y0) * 100 + "%" }}>
                  <span>{pretty(kind)}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="vp-frame vp-frame-3d">
              <Viewer build={build} step={showBefore ? previous.index : step.index} highlight={!showBefore}
                      label={`Assembly ${showBefore ? "before" : "after"} step ${step.index}`} />
            </div>
          )}
          {!general && <p className="vp-caption">{showBefore ? "Assembly before the current step." : "New parts are highlighted in amber."}{build.domain !== "breadboard" && " Drag to rotate."}</p>}
          {!!highlights.length && <p className="vp-caption">Highlights show matching parts from the original scan.</p>}
        </div>}
        <div className="vp-col vp-assembly-panel">
          <section className="vp-current-step">
            <h2>Step {i + 1} of {steps.length}</h2>
            <div className="vp-stepbar" role="progressbar" aria-label="Assembly progress" aria-valuemin={1} aria-valuemax={steps.length} aria-valuenow={i + 1}>
              <i style={{ width: `${((i + 1) / steps.length) * 100}%` }} />
            </div>
            <div className="vp-step-copy" aria-live="polite">
              <p className="vp-instruction">{action}</p>
              {stepFitNote(step) && <p className="vp-step-tip">Inferred connection · {stepFitNote(step)}</p>}
              {tip && <p className="vp-step-tip"><strong>Tip</strong> {tip}</p>}
            </div>
            {general && step.adds.length > 0 && (
              <div className="vp-step-parts">
                <Viewer build={build} step={step.index} label="Parts introduced in this step" />
              </div>
            )}
            {!general && step.adds.length > 0 && (
              <>
                <h3 className="vp-group">Parts and placement</h3>
                <ul className="vp-placement">
                  {step.adds.map((part, index) => (
                    <li key={index}>
                      <strong>{partName(part)}</strong>
                      <span>{placeText(part, build.domain)}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
            <footer className="vp-step-controls">
              <div className="vp-assembly-actions" role="group" aria-label="Step navigation">
                <button type="button" className="vp-ghost" onClick={() => goTo(i - 1)} disabled={i === 0}>Previous</button>
                <button type="button" className="vp-go" onClick={() => (last ? onBack() : goTo(i + 1))}>{last ? "Finish" : "Next step →"}</button>
              </div>
              <CheckWork key={step.index} build={build} step={step.index} />
            </footer>
          </section>
          <nav className="vp-step-picker" aria-label="Assembly steps">
            <p>Jump to step</p>
            <ol className="vp-step-list">
              {steps.map((entry, index) => (
                <li key={entry.index}>
                  <button type="button" aria-current={index === i ? "step" : undefined}
                          aria-label={`Step ${index + 1}`}
                          title={readableInstruction(entry.instruction)} onClick={() => goTo(index)}>
                    {index + 1}
                  </button>
                </li>
              ))}
            </ol>
          </nav>
        </div>
      </div>
      <LivePanel key={revision} plan={livePlan} build={build} onPlanRevision={(next) => {
        setRevisedPlan(next);
        setBuild((old) => ({...old,meta:{...old.meta,...next.meta},steps:old.steps.map((step,index) => ({
          ...step,instruction:next.steps[index].instruction,expected_result:next.steps[index].expected_result,
          spoken_instruction:next.steps[index].spoken_instruction,reference:next.steps[index].reference,
        }))}));
      }} />
    </div>
  );
}
