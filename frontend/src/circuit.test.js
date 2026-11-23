import test from "node:test";
import assert from "node:assert/strict";
import { boardGeometry, issuesAt, parseHole, stepStatus, wireColor, wirePath } from "./circuit.js";

const view = {
  board: { id: "breadboard_half", columns: 30, rails: true },
  parts: [
    { id: "U1", label: "Arduino Uno", mount: "offboard", color: "#1f6fb2", step: 0, pins: [] },
    { id: "R1", label: "220 Ω resistor", mount: "inline", step: 1, pins: [{ name: "1", hole: "c1" }, { name: "2", hole: "c5" }] },
  ],
  wires: [
    { id: "W1", from: { component: "U1", pin: "D13" }, to: { hole: "a1" }, color: "yellow", step: 3 },
    { id: "W2", from: { component: "U1", pin: "GND" }, to: { hole: "t-1" }, color: "black", step: 2 },
  ],
  steps: [{ index: 1 }, { index: 2 }, { index: 3 }],
  report: { issues: [{ step: 2, severity: "warning", message: "a" }, { step: null, severity: "warning", message: "b" }] },
};

test("holes parse and sit on the grid", () => {
  assert.deepEqual(parseHole("a10"), { row: "a", col: 10 });
  assert.deepEqual(parseHole("T+3"), { row: "t+", col: 3 });
  assert.equal(parseHole("k1"), null);
  const g = boardGeometry(view);
  const a1 = g.holeXY("a1");
  const a2 = g.holeXY("a2");
  const f1 = g.holeXY("f1");
  assert.ok(a2.x > a1.x && f1.y > a1.y);
  assert.ok(g.holeXY("t+1").y < a1.y && g.holeXY("b+1").y > g.holeXY("j1").y);
});

test("off-board parts list only the pins wires use, in order", () => {
  const g = boardGeometry(view);
  assert.deepEqual(g.boxes[0].pins, ["D13", "GND"]);
  assert.ok(g.endXY(view.wires[0].from).y < g.endXY(view.wires[1].from).y);
  assert.ok(g.width > g.holeXY("a30").x);
});

test("step status and issues", () => {
  assert.equal(stepStatus(3, 2), "later");
  assert.equal(stepStatus(2, 2), "new");
  assert.equal(stepStatus(1, 2), "shown");
  assert.equal(issuesAt(view, 1).length, 1);
  assert.equal(issuesAt(view, 2).length, 2);
  assert.equal(wireColor("BLACK"), "#3a3a3f");
  assert.match(wirePath({ x: 0, y: 0 }, { x: 10, y: 0 }), /^M 0 0 Q/);
});
