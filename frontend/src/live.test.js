// Run with: node --test frontend/src/live.test.js
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  planFromBuild, applyAnswer, cameraError, emptyLive, lineFor, progress, sendFrame, sendText, spokenText, startSession, verdictLabel,
} from "./live.js";

const ev = (seq, kind, text, extra = {}) => ({ seq, kind, text, t: 0, step: 1, ...extra });

test("events become transcript lines, status events do not", () => {
  assert.deepEqual(lineFor(ev(1, "user", "is this right?")), { seq: 1, text: "is this right?", who: "you", tone: "plain" });
  assert.equal(lineFor(ev(2, "step", "Step 1 of 5: Fold.")).tone, "step");
  assert.equal(lineFor(ev(3, "note", "Safety: Keep the power off.")).tone, "safety");
  assert.equal(lineFor(ev(4, "note", "You will need: paper.")).tone, "quiet");
  assert.equal(lineFor(ev(5, "finished", "Task complete.")).tone, "done");
  assert.equal(lineFor(ev(6, "status", "", { status: "correct" })), null);
  const warning = lineFor(ev(7, "warning", "I can't check the build right now.", { detail: "GeminiError: HTTP 429" }));
  assert.deepEqual([warning.tone, warning.note], ["warn", "GeminiError: HTTP 429"]);
});

test("advice says who wrote it, and a camera-triggered one is marked as a fix", () => {
  const model = lineFor(ev(1, "advice", "Turn the LED around.", { trigger: "vision", source: "gemini-3.8-flash" }));
  assert.deepEqual([model.tone, model.note], ["fix", "from gemini-3.8-flash"]);
  assert.equal(lineFor(ev(2, "advice", "Do X.", { trigger: "speech", source: "rules" })).note, "");
  assert.match(lineFor(ev(3, "advice", "Do X.", { trigger: "idle", source: "fallback" })).note, /did not answer/);
});

test("only what the user needs to hear is spoken", () => {
  assert.equal(spokenText(ev(1, "step", "Step 1 of 5: Fold.")), "Fold.");
  assert.equal(spokenText(ev(2, "advice", "Turn it.")), "Turn it.");
  assert.equal(spokenText(ev(3, "note", "Safety: Hot.")), "Safety: Hot.");
  assert.equal(spokenText(ev(4, "note", "You will need: paper.")), "");
  assert.equal(spokenText(ev(5, "user", "hello")), "");
  assert.equal(spokenText(ev(6, "status", "")), "");
});

test("answers are folded in once, in order, and repeats are ignored", () => {
  const first = { events: [ev(1, "note", "Task: X"), ev(2, "step", "Step 1 of 2: A")], state: { step: 1, total: 2 } };
  let live = applyAnswer(emptyLive, first);
  assert.deepEqual(live.lines.map((l) => l.seq), [1, 2]);
  assert.equal(live.fresh.length, 2);

  live = applyAnswer(live, first); // the same answer again (a retry)
  assert.equal(live.lines.length, 2);
  assert.equal(live.fresh.length, 0);

  live = applyAnswer(live, { events: [ev(3, "status", "", { status: "correct" }), ev(4, "step", "Step 2 of 2: B")],
                             state: { step: 2, total: 2 } });
  assert.deepEqual(live.lines.map((l) => l.seq), [1, 2, 4]);
  assert.equal(live.lastSeq, 4);
  assert.equal(live.state.step, 2);

  const quiet = applyAnswer(live, { events: [], state: { step: 2, total: 2, looks: 3 } });
  assert.equal(quiet.lines, live.lines); // unchanged list, so the page does not re-render it
  assert.equal(quiet.state.looks, 3);
});

test("progress counts finished steps", () => {
  assert.deepEqual(progress(null), { done: 0, total: 0, percent: 0 });
  assert.deepEqual(progress({ step: 1, total: 5, finished: false }), { done: 0, total: 5, percent: 0 });
  assert.deepEqual(progress({ step: 3, total: 5, finished: false }), { done: 2, total: 5, percent: 40 });
  assert.deepEqual(progress({ step: 5, total: 5, finished: true }), { done: 5, total: 5, percent: 100 });
});

test("camera badge", () => {
  assert.equal(verdictLabel(null).text, "Jarvis has not looked yet");
  assert.equal(verdictLabel({ looks: 0 }).text, "Jarvis has not looked yet");
  assert.deepEqual(verdictLabel({ looks: 2, seen_status: "incorrect" }), { text: "Something is off", tone: "bad" });
  assert.equal(verdictLabel({ looks: 1, seen_status: "correct" }).tone, "ok");
  assert.equal(verdictLabel({ looks: 1, seen_status: "uncertain" }).text, "Could not tell from that view");
});

test("camera problems are explained", () => {
  assert.match(cameraError({ name: "NotAllowedError" }), /blocked/);
  assert.match(cameraError({ name: "NotFoundError" }), /No camera/);
  assert.match(cameraError({ name: "NotReadableError" }), /another app/);
  assert.match(cameraError(new Error("odd")), /could not be started/);
});

test("requests go to the loop API and server errors are passed on", async (t) => {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    calls.push({ url, options });
    if (url.endsWith("/say")) return { ok: false, status: 404, json: async () => ({ error: "no such session" }) };
    return { ok: true, status: 200, json: async () => ({ id: "abc", events: [], state: {} }) };
  });
  await startSession({ title: "T" });
  assert.equal(calls[0].url, "/api/loop/sessions");
  assert.deepEqual(JSON.parse(calls[0].options.body), { plan: { title: "T" }, quiet_mode:false, start_step:1, start_paused:false });

  await sendFrame("abc", new Blob(["x"]), true);
  assert.equal(calls[1].url, "/api/loop/sessions/abc/frame");
  assert.equal(calls[1].options.body.get("check"), "1");
  await sendFrame("abc", new Blob(["x"]));
  assert.equal(calls[2].options.body.get("check"), null);

  await assert.rejects(sendText("abc", "hi"), /no such session/);
});

test("an unreachable server is explained", async (t) => {
  t.mock.method(globalThis, "fetch", async () => { throw new TypeError("fetch failed"); });
  await assert.rejects(startSession({}), /Cannot reach the Jarvis server/);
});

test("temporary visual service failures stay silent", () => {
  assert.equal(spokenText({kind: "warning", source: "vision unavailable", text: "Retrying automatically"}), "");
});


test("photo-guided completion uses the visible result, not the materials list", () => {
  const plan = planFromBuild({ build_id: "car", name: "Finish car", domain: "anything", steps: [
    { index: 1, title: "Attach trim", instruction: "Seat the trim.", action_type: "assembly",
      expected_result: "Both trim pieces sit flush on the chassis.", adds: [] },
    { index: 2, instruction: "Show the underside connectors.", adds: [] },
  ] });
  assert.equal(plan.steps[0].expected_result, "Both trim pieces sit flush on the chassis.");
  assert.equal(plan.steps[0].title, "Attach trim");
  assert.equal(plan.steps[1].expected_result, "Show the underside connectors.");
});


test("walkthrough materials use the backend quantity schema", () => {
  const plan = planFromBuild({build_id:"car", name:"Car", domain:"anything", steps:[
    {index:1,instruction:"Attach trim.",expected_result:"Trim is seated.",adds:[
      {kind:"tile_1x4",attributes:{color:"blue",count:2},location:[0]}]}]});
  assert.equal(plan.materials[0].quantity,"2");
  assert.equal(plan.materials[0].kind,"material");
});


test("original parts and target references stay attached to live guidance", () => {
 const assets=[{id:"abc",label:"source"},{id:"def",label:"target"}];
 const plan=planFromBuild({build_id:"car",name:"Car",domain:"anything",meta:{visual_context:assets},steps:[{index:1,instruction:"Attach trim.",adds:[]}]});
 assert.deepEqual(plan.meta.visual_context,assets);
});
