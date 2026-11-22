// Geometry for drawing a circuit plan (plan.meta.circuit_view from jarvis_circuit) as a breadboard.
// Plain JavaScript so it can be tested without a browser.

export const PITCH = 16;
const ROWS = "abcdefghij";
const LEFT = 190; // room for off-board parts (an Arduino) on the left
const TOP = 26;

const WIRE_HEX = {
  red: "#e5484d", black: "#3a3a3f", yellow: "#f5c542", green: "#46b07a", blue: "#4a8df0", orange: "#f08a3c",
  white: "#f1f1f1", purple: "#a77de8", brown: "#8a5a3b", grey: "#9a9aa0", gray: "#9a9aa0",
};
const PART_HEX = { red: "#ff5a52", green: "#4fd18b", yellow: "#ffd84a", blue: "#5aa2ff", white: "#f6f6f6", orange: "#ff9a3c" };

export const wireColor = (name) => WIRE_HEX[String(name || "").toLowerCase()] || WIRE_HEX.yellow;
export const partColor = (value) => PART_HEX[String(value || "").toLowerCase()] || (String(value || "").startsWith("#") ? value : "#9a9aa0");

export function parseHole(name) {
  const m = /^([a-j]|[tb][+-])(\d{1,3})$/.exec(String(name || "").trim().toLowerCase());
  return m ? { row: m[1], col: Number(m[2]) } : null;
}

// y of each row: rails above and below, rows a-e, the centre gap, rows f-j.
function rowY(row) {
  const rails = { "t+": 0, "t-": 1 };
  if (row in rails) return TOP + rails[row] * PITCH;
  const i = ROWS.indexOf(row);
  if (i >= 0) {
    const base = TOP + 3 * PITCH;
    return base + i * PITCH + (i >= 5 ? PITCH * 1.25 : 0);
  }
  const bottom = TOP + 3 * PITCH + 10 * PITCH + PITCH * 1.25 + PITCH;
  return row === "b-" ? bottom : bottom + PITCH;
}

export function boardGeometry(view) {
  const columns = view?.board?.columns || 0;
  const rails = Boolean(view?.board?.rails);
  const boardWidth = columns ? (columns + 1) * PITCH : 0;
  const boardHeight = columns ? rowY("b+") - TOP + 2 * PITCH : 0;
  const holeXY = (name) => {
    const h = parseHole(name);
    if (!h) return null;
    return { x: LEFT + h.col * PITCH, y: rowY(h.row) };
  };

  // Off-board parts: boxes down the left side; each shows only the pins that wires use.
  const used = new Map();
  for (const w of view?.wires || []) {
    for (const end of [w.from, w.to]) {
      if (end?.component) {
        if (!used.has(end.component)) used.set(end.component, []);
        if (!used.get(end.component).includes(end.pin)) used.get(end.component).push(end.pin);
      }
    }
  }
  const boxes = [];
  let y = 8;
  for (const p of view?.parts || []) {
    if (p.mount !== "offboard") continue;
    const pins = used.get(p.id) || [];
    const height = Math.max(44, 30 + pins.length * PITCH);
    boxes.push({ id: p.id, label: p.label, color: p.color, step: p.step, x: 8, y, width: LEFT - 70, height, pins });
    y += height + 12;
  }
  const pinXY = (component, pin) => {
    const box = boxes.find((b) => b.id === component);
    if (!box) return null;
    const i = box.pins.indexOf(pin);
    return { x: box.x + box.width, y: box.y + 26 + Math.max(0, i) * PITCH };
  };
  const endXY = (end) => (end?.hole ? holeXY(end.hole) : pinXY(end?.component, end?.pin));
  const width = LEFT + boardWidth + PITCH;
  const height = Math.max(TOP + boardHeight, y) + 8;
  return { columns, rails, width, height, left: LEFT, top: TOP, boardWidth, boardHeight, holeXY, pinXY, endXY, boxes, rowY };
}

// A gentle arc between two points, bowing away from the board's middle so wires stay readable.
export function wirePath(a, b) {
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy) || 1;
  const bow = Math.min(28, len * 0.22);
  const cx = mx - (dy / len) * bow;
  const cy = my + (dx / len) * bow * (dy === 0 ? -1 : 1);
  return `M ${a.x} ${a.y} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${b.x} ${b.y}`;
}

// What to draw at a given step: items placed later are hidden, this step's items are marked new.
export function stepStatus(itemStep, step) {
  if (!step) return "shown";
  if (itemStep > step) return "later";
  return itemStep === step ? "new" : "shown";
}

export function issuesAt(view, step) {
  const issues = view?.report?.issues || [];
  return step ? issues.filter((i) => i.step === null || i.step <= step) : issues;
}
