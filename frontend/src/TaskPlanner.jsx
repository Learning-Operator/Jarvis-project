import { useEffect, useRef, useState } from "react";
import "./vision.css";
import "./taskplanner.css";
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
      <h2>{plan.title}</h2>
      <p className="tp-goal">{plan.goal}</p>
      <p className="tp-meta">{plan.steps.length} steps · made by {plan.meta?.model || "an unknown model"}</p>
      {plan.safety_notes.length > 0 && (
        <div className="tp-safety" role="note">
          <b>Safety first</b>
          <ul>{plan.safety_notes.map((n) => <li key={n}>{n}</li>)}</ul>
        </div>
      )}
      {plan.assumptions.length > 0 && (
        <details className="tp-assume">
          <summary>Jarvis assumed {plan.assumptions.length} thing{plan.assumptions.length === 1 ? "" : "s"}</summary>
          <ul>{plan.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
        </details>
      )}
      <div className="tp-materials">
        <MaterialList title="You will need" items={supplies} />
        <MaterialList title="Tools" items={tools} />
      </div>
      <ol className="tp-steps">
        {plan.steps.map((s) => (
          <li key={s.index}>
            <h3>{s.title}</h3>
            <p>{s.instruction}</p>
            <p className="tp-expect"><b>Camera should see</b> {s.expected_result}</p>
            {s.common_mistakes.length > 0 && (
              <p className="tp-mistakes"><b>Watch out</b> {s.common_mistakes.join(" ")}</p>
            )}
          </li>
        ))}
      </ol>
      <details className="tp-json">
        <summary>The JSON handed to the main model</summary>
        <button type="button" className="vp-ghost" onClick={onCopy}>{copied ? "Copied" : "Copy JSON"}</button>
        <pre>{JSON.stringify(plan, null, 2)}</pre>
      </details>
    </section>
  );
}

export default function TaskPlanner({ onPlan }) {
  const [task, setTask] = useState("");
  const [answers, setAnswers] = useState("");
  const [plan, setPlan] = useState(null);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState("");
  const [status, setStatus] = useState(null);
  const [examples, setExamples] = useState([]);
  const [copied, setCopied] = useState(false);
  const abortRef = useRef(null);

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

  async function run(prompt) {
    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    setError("");
    setPlan(null);
    try {
      show(await generatePlan(prompt, controller.signal));
    } catch (err) {
      if (err.name !== "AbortError") setError(friendlyError(err.message));
    } finally {
      abortRef.current = null;
      setBusy(false);
    }
  }

  function submit(event) {
    event.preventDefault();
    if (task.trim() && !busy) run(task);
  }

  function answer(event) {
    event.preventDefault();
    if (answers.trim() && !busy) run(followUpPrompt(task, plan.clarifying_questions, answers));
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
    <div className="vp-shell tp-shell">
      <header className="vp-head">
        <h1>What do you want to do?</h1>
        <p>Describe a hands-on task. Jarvis turns it into steps a camera can check.</p>
      </header>
      <p className={`tp-status ${light.tone}`}><span className="tp-light" />{light.text}</p>
      <form className="tp-form" onSubmit={submit}>
        <label htmlFor="tp-task" className="tp-label">Your task</label>
        <textarea
          id="tp-task"
          value={task}
          rows={3}
          maxLength={2000}
          placeholder="For example: help me replace a flat inner tube on my bike"
          onChange={(event) => setTask(event.target.value)}
          disabled={busy}
        />
        <div className="tp-row">
          <button type="submit" className="vp-go" disabled={busy || !task.trim()}>{busy ? "Planning…" : "Plan it"}</button>
          {busy && <button type="button" className="vp-ghost" onClick={() => abortRef.current && abortRef.current.abort()}>Cancel</button>}
          {busy && <span className="tp-wait">Working for {formatElapsed(elapsed)}. A local model can take a minute or two.</span>}
        </div>
      </form>
      {examples.length > 0 && (
        <div className="tp-examples">
          <span>Or load a saved example:</span>
          {examples.map((e) => (
            <button key={e.id} type="button" className="tp-chip" onClick={() => loadExample(e.id)} disabled={busy}>{e.title}</button>
          ))}
        </div>
      )}
      {error && <div className="vp-error" role="alert"><b>That did not work.</b>{error}</div>}
      {plan && plan.needs_clarification && (
        <section className="tp-clarify" aria-live="polite">
          <h2>A bit more detail, please</h2>
          <ul>{plan.clarifying_questions.map((q) => <li key={q}>{q}</li>)}</ul>
          <form onSubmit={answer}>
            <textarea
              value={answers}
              rows={2}
              aria-label="Your answer"
              placeholder="Your answer"
              onChange={(event) => setAnswers(event.target.value)}
              disabled={busy}
            />
            <div className="tp-row">
              <button type="submit" className="vp-go" disabled={busy || !answers.trim()}>Plan again</button>
            </div>
          </form>
        </section>
      )}
      {plan && !plan.needs_clarification && <Plan plan={plan} onCopy={copyJson} copied={copied} />}
    </div>
  );
}
