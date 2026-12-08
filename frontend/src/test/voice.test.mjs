import test from "node:test";
import assert from "node:assert/strict";
import { SpeechQueue } from "../voice/queue.js";
import { Vad } from "../voice/vad.js";
import { encodeWav, downsample } from "../voice/wav.js";

function rig() {
  let t = 0; const spoken = []; let pending = null; let cancels = 0;
  const q = new SpeechQueue({ now: () => t, cancel: () => { cancels++; pending = null; },
    speak: (text, done) => { spoken.push(text); pending = done; } });
  return { q, spoken, finish: () => { const d = pending; pending = null; d && d(); }, adv: (ms) => (t += ms), cancels: () => cancels };
}

test("speaks in order", () => {
  const r = rig(); r.q.say("one"); r.q.say("two");
  assert.deepEqual(r.spoken, ["one"]); r.finish(); assert.deepEqual(r.spoken, ["one", "two"]);
});
test("urgent cuts in", () => {
  const r = rig(); r.q.say("long answer"); r.q.say("Move that wire left.", { priority: 1 });
  assert.deepEqual(r.spoken, ["long answer", "Move that wire left."]); assert.equal(r.cancels(), 1);
});
test("stale item is dropped", () => {
  const r = rig(); r.q.say("first"); r.q.say("old fix", { ttlMs: 2000 });
  r.adv(5000); r.finish(); assert.deepEqual(r.spoken, ["first"]);
});
test("same key replaces older", () => {
  const r = rig(); r.q.say("busy"); r.q.say("fix A", { key: "fix" }); r.q.say("fix B", { key: "fix" });
  r.finish(); assert.deepEqual(r.spoken, ["busy", "fix B"]);
});
test("barge-in silences and clears backlog", () => {
  const r = rig(); r.q.say("a"); r.q.say("b"); r.q.bargeIn();
  assert.equal(r.q.speaking, false); r.finish(); assert.deepEqual(r.spoken, ["a"]);
});

test("vad: start, end after silence, ignores blips", () => {
  const v = new Vad(); const ev = [];
  for (let i = 0; i < 50; i++) v.push(0.004);
  v.push(0.2); for (let i = 0; i < 10; i++) v.push(0.004);   // one-frame blip
  assert.equal(v.active, false);
  for (let i = 0; i < 10; i++) { const e = v.push(0.2); if (e) ev.push(e); }
  for (let i = 0; i < 50; i++) { const e = v.push(0.004); if (e) ev.push(e); }
  assert.deepEqual(ev, ["start", "end"]);
});
test("vad: ends at max length", () => {
  const v = new Vad({ maxMs: 400 }); let end = false;
  for (let i = 0; i < 100; i++) if (v.push(0.3) === "end") end = true;
  assert.ok(end);
});

test("wav header and size", async () => {
  const b = encodeWav(new Float32Array(16000), 16000); const d = new DataView(await b.arrayBuffer());
  assert.equal(b.size, 44 + 32000); assert.equal(d.getUint32(24, true), 16000);
  assert.equal(String.fromCharCode(d.getUint8(0), d.getUint8(1), d.getUint8(2), d.getUint8(3)), "RIFF");
});
test("downsample 48k to 16k", () => {
  assert.equal(downsample(new Float32Array(4800), 48000, 16000).length, 1600);
});


test("vad: background below threshold cannot interrupt, closer voice opens the gate", () => {
  const vad=new Vad({minRms:0.015});
  for(let i=0;i<100;i++) assert.equal(vad.push(0.005),null);
  let started=false;
  for(let i=0;i<10;i++) if(vad.push(0.03)==="start") started=true;
  assert.equal(started,true);
  for(let i=0;i<20;i++) assert.equal(vad.push(0.012),null);
  let ended=false;
  for(let i=0;i<30;i++) if(vad.push(0)==="end") ended=true;
  assert.equal(ended,true);
});
