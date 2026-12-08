import { useEffect, useRef, useState } from "react";
import "./vision.css";
import "./taskplanner.css";
import CircuitView from "./CircuitView.jsx";
import Viewer from "./Viewer.jsx";
import {
  fetchExample, fetchExamples, fetchStatus, followUpPrompt, formatElapsed, friendlyError, generatePlan, statusLine,
} from "./planner.js";

function MaterialList({ title, items }) {
  if (items.length === 0) return null;
  return (
    <div>
      <h3 className="vp-group">{title}</h3>
      <ul className="tp-list">
        {items.map((m) => (
          <li key={m.name}>{m.quantity ? `${m.name} (${m.quantity})` : m.name}</li>
        ))}
      </ul>
    </div>
  );
}

function Plan({ plan, onCopy, copied }) {
  const tools = plan.materials.filter((m) => m.kind === "tool");
  const supplies = plan.materials.filter((m) => m.kind !== "tool");
  return (
    <section className="tp-plan">
      <header className="tp-plan-header">
        <h2>{plan.title}</h2>
        <p className="tp-goal">{plan.goal}</p>
        <p className="tp-meta">{plan.steps.length} {plan.steps.length === 1 ? "step" : "steps"}</p>
      </header>
      {plan.safety_notes.length > 0 && (
        <div className="tp-safety" role="note">
          <b>Safety first</b>
          <ul>{plan.safety_notes.map((n) => <li key={n}>{n}</li>)}</ul>
        </div>
      )}
      {plan.assumptions.length > 0 && (
        <details className="tp-assume">
          <summary>Assumptions</summary>
          <ul>{plan.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
        </details>
      )}
      {plan.materials.length > 0 && (
        <div className="tp-materials">
          <MaterialList title="Materials" items={supplies} />
          <MaterialList title="Tools" items={tools} />
        </div>
      )}
      {plan.meta?.circuit_view && (
        <CircuitView key={`${plan.meta.circuit_id}|${plan.meta.generated_at || ""}`} view={plan.meta.circuit_view} />
      )}
      {plan.meta?.reference_build && <div className="vp-frame vp-frame-3d">
        <Viewer build={plan.meta.reference_build} label="Computed task geometry" />
      </div>}
      <ol className="tp-steps" aria-label="Instructions">
        {plan.steps.map((s) => (
          <li key={s.index}>
            <h3>{s.title}</h3>
            <p>{s.instruction}</p>
            <p className="tp-step-check"><strong>Check</strong> {s.expected_result}</p>
            {s.common_mistakes.length > 0 && (
              <details className="tp-step-mistakes">
                <summary>Common mistakes</summary>
                <ul>{s.common_mistakes.map((mistake, index) => <li key={index}>{mistake}</li>)}</ul>
              </details>
            )}
          </li>
        ))}
      </ol>
      <details className="tp-json">
        <summary>Plan JSON</summary>
        <button type="button" className="vp-ghost" onClick={onCopy}>{copied ? "Copied" : "Copy JSON"}</button>
        <pre>{JSON.stringify(plan, null, 2)}</pre>
      </details>
    </section>
  );
}

export default function TaskPlanner({ externalPlan = null, showSetup = true, showPlan = true, context, task, onPlan, children, renderFooter }) {
  const [answers, setAnswers] = useState("");
  const [plan, setPlan] = useState(null);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState("");
  const [status, setStatus] = useState(null);
  const [examples, setExamples] = useState([]);
  const [copied, setCopied] = useState(false);
  const abortRef = useRef(null);

  useEffect(() => {
    if (externalPlan) setPlan(externalPlan);
  }, [externalPlan]);

  useEffect(() => {
    fetchStatus().then(setStatus);
    fetchExamples().then(setExamples);
  }, []);

  useEffect(() => {
    if (!busy) return undefined;
    setElapsed(0);
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  function show(next) {
    setPlan(next);
    setAnswers("");
    setError("");
    if (onPlan) onPlan(next);
  }

  async function run(prompt, followUpAnswers = {}) {
    if (abortRef.current) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setChecking(true);
    setError("");
    try {
      const latest = await fetchStatus();
      if (controller.signal.aborted) return;
      setStatus(latest);
      if (!latest || latest.reachable === false || latest.model_installed === false) {
        setError(statusLine(latest).text);
        return;
      }
      setChecking(false);
      setBusy(true);
      setElapsed(0);
      setPlan(null);
      onPlan?.(null);
      show(await generatePlan(prompt, controller.signal, { ...context, follow_up_answers: followUpAnswers }));
    } catch (err) {
      if (err.name !== "AbortError") setError(friendlyError(err.message));
    } finally {
      abortRef.current = null;
      setChecking(false);
      setBusy(false);
    }
  }

  function answer(event) {
    event.preventDefault();
    if (answers.trim() && !busy) run(followUpPrompt(task, plan.clarifying_questions, answers),
      Object.fromEntries(plan.clarifying_questions.map((question) => [question, answers.trim()])));
  }

  async function loadExample(id) {
    setError("");
    try {
      show(await fetchExample(id));
    } catch (err) {
      setError(err.message);
    }
  }

  async function copyJson() {
    try {
      await navigator.clipboard.writeText(JSON.stringify(plan, null, 2));
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setError("Could not copy automatically. Open the JSON and copy it by hand.");
    }
  }

  const light = statusLine(status);
  return (
    <>
      <div hidden={!showSetup}>{children({
        planTask: run,
        planning: busy || checking,
        checkingPlanner: checking,
        cancelPlan: () => abortRef.current?.abort(),
        savedExamples: examples.length > 0 && (
          <details className="tp-example-menu">
            <summary>Saved examples</summary>
            <div className="tp-examples">
              {examples.map((e) => (
                <button key={e.id} type="button" className="tp-chip" onClick={() => loadExample(e.id)}
                        disabled={busy || checking}>{e.title}</button>
              ))}
            </div>
          </details>
        ),
      })}</div>
      <div className="vp-shell tp-shell" hidden={!showPlan && !error && !busy && !checking && !plan?.needs_clarification}>
        <div className="tp-feedback">
          {checking ? <p className="tp-wait" role="status">Checking planner availability…</p>
            : busy ? <p className="tp-wait" role="status">Planning · {formatElapsed(elapsed)}</p>
            : error && <p className="tp-status off" role="alert">{error}</p>}
        </div>
        {showSetup && plan?.needs_clarification && <p className="tp-status" role="status">
          {plan.clarifying_questions[0]} Update the project prompt above and generate again.
        </p>}
        {showPlan && !plan && <p>Create a project or choose a saved example on the Project tab to see its steps here.</p>}
        {showPlan && plan && !plan.needs_clarification && <Plan plan={plan} onCopy={copyJson} copied={copied} />}
      </div>
      {renderFooter(<p className={`tp-status ${light.tone}`}><span className="tp-light" />{light.text}</p>)}
    </>
  );
}
