import { useState, useEffect } from "react";
import { sayCorrection } from "./voice/speaker.js";
import { useRef, useState } from "react";

// "Check my work": send a photo of the workspace and ask whether this step looks done.
// The answer is the vision model's judgement from one photo, and the card says so.
export default function CheckWork({ build, step }) {
  const input = useRef(null);
  const [state, setState] = useState({ busy: false, error: "", result: null });
  useEffect(() => { if (state.result?.fix) sayCorrection(state.result.fix); }, [state.result]);

  async function send(file) {
    if (!file) return;
    setState({ busy: true, error: "", result: null });
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("build", JSON.stringify(build));
      form.append("step", String(step));
      const response = await fetch("/api/vision/step-check", { method: "POST", body: form });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
      setState({ busy: false, error: "", result: data });
    } catch (err) {
      setState({ busy: false, error: err.message, result: null });
    }
  }

  const { busy, error, result } = state;
  const verdict = result && (result.step_done === true ? "done" : result.step_done === false ? "notyet" : "unsure");
  return (
    <div className="vp-check">
      <button className="vp-checkbtn" type="button" disabled={busy} onClick={() => input.current?.click()}>
        {busy ? "Checking photo…" : "Check work with a photo"}
      </button>
      <input ref={input} type="file" accept="image/*" capture="environment" hidden disabled={busy}
             onChange={(e) => { send(e.target.files?.[0]); e.target.value = ""; }} />
      {error && <div className="vp-error" role="alert"><b>That did not work.</b>{error}</div>}
      {result && (
        <div className={`vp-verdict ${verdict}`} role="status">
          <b>{verdict === "done" ? "Looks done" : verdict === "notyet" ? "Not quite yet" : "Can't tell from this photo"}</b>
          {result.what_i_see && <p>{result.what_i_see}</p>}
          {result.problem && <p>Problem: {result.problem}</p>}
          {result.fix && <p>Try: {result.fix}</p>}
          <small>{result.method}</small>
        </div>
      )}
    </div>
  );
}
