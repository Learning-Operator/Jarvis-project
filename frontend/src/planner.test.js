// Run with: node --test frontend/src/planner.test.js   (no install needed)
import assert from "node:assert/strict";
import test from "node:test";
import {
  MAX_PROMPT, fetchExamples, fetchStatus, followUpPrompt, formatElapsed, friendlyError, generatePlan, statusLine,
} from "./planner.js";

const reply = (status, body) => async () => ({ ok: status >= 200 && status < 300, status, json: async () => body });

test("followUpPrompt keeps the request, the questions and the answer", () => {
  const out = followUpPrompt(" build a shelf ", ["What wall?"], " drywall ");
  assert.match(out, /^build a shelf/);
  assert.match(out, /Question: What wall\?/);
  assert.match(out, /Answer: drywall$/);
});

test("followUpPrompt never exceeds the server limit and keeps the answer", () => {
  const out = followUpPrompt("x".repeat(5000), ["q".repeat(500)], "my answer");
  assert.ok(out.length <= MAX_PROMPT);
  assert.match(out, /my answer$/);
});

test("statusLine covers every state", () => {
  assert.equal(statusLine(null).tone, "off");
  assert.equal(statusLine({ reachable: false, message: "down" }).text, "down");
  assert.equal(statusLine({ reachable: true, model_installed: false, message: "pull it" }).tone, "warn");
  assert.equal(statusLine({ reachable: null, model: "m" }).tone, "warn");
  assert.deepEqual(statusLine({ reachable: true, model_installed: true, model: "qwen3.5:9b" }),
    { tone: "ok", text: "Model ready: qwen3.5:9b" });
});

test("friendlyError points at the examples only when the model is the problem", () => {
  assert.match(friendlyError("could not reach Ollama at x"), /saved example/);
  assert.equal(friendlyError("the request is empty"), "the request is empty");
});

test("formatElapsed", () => {
  assert.equal(formatElapsed(7), "7s");
  assert.equal(formatElapsed(75), "1m 15s");
  assert.equal(formatElapsed(-3), "0s");
});

test("generatePlan returns the plan, or throws the server's message", async () => {
  globalThis.fetch = reply(200, { title: "T", steps: [] });
  assert.equal((await generatePlan("hi")).title, "T");
  globalThis.fetch = reply(503, { error: "could not reach Ollama" });
  await assert.rejects(generatePlan("hi"), /could not reach Ollama/);
  globalThis.fetch = async () => ({ ok: false, status: 500, json: async () => { throw new Error("not json"); } });
  await assert.rejects(generatePlan("hi"), /server answered 500/);
});

test("generatePlan posts the prompt as JSON", async () => {
  let seen;
  globalThis.fetch = async (url, options) => { seen = { url, options }; return reply(200, {})(); };
  await generatePlan("fold a plane");
  assert.equal(seen.url, "/api/instructions/generate");
  assert.equal(JSON.parse(seen.options.body).prompt, "fold a plane");
});

test("fetchStatus and fetchExamples fail soft", async () => {
  globalThis.fetch = async () => { throw new Error("offline"); };
  assert.equal(await fetchStatus(), null);
  assert.deepEqual(await fetchExamples(), []);
  globalThis.fetch = reply(200, { not: "a list" });
  assert.deepEqual(await fetchExamples(), []);
});
