import { paintOf } from "./paint.js";

// Mirrors breadboard.py: 30 columns, rows 0-9, two halves (0-4 and 5-9) with a gap between.
const COLS = 30, ROWS = 10, CELL = 22, PAD = 18, GAP = 18;
const TOP = 40;                                  // room above the board for the battery body
const W = PAD * 2 + (COLS - 1) * CELL;
const H = TOP + PAD * 2 + (ROWS - 1) * CELL + GAP;

const int = (v, d) => (Number.isFinite(Number(v)) && v !== null && v !== "" ? Number(v) : d);
const xy = ([c, r]) => [PAD + (c - 1) * CELL, TOP + PAD + r * CELL + (r >= 5 ? GAP : 0)];

function pinsOf(e) {
  const [c, r] = e.location || [];
  const a = e.attributes || {};
  if (e.kind === "resistor") return [[c, r], [c + int(a.span, 3), r]];
  if (e.kind === "led") {
    const p = [[c, r], [c + 1, r]];
    return a.anode === "right" ? [p[1], p[0]] : p;
  }
  if (e.kind === "wire" || e.kind === "battery") {
    return a.to_col == null || a.to_row == null ? null : [[c, r], [int(a.to_col), int(a.to_row)]];
  }
  return null;
}

function Part({ e, hot }) {
  const pins = pinsOf(e);
  if (!pins) return null;
  const [p, q] = pins.map(xy);
  const mx = (p[0] + q[0]) / 2, my = (p[1] + q[1]) / 2;
  const glow = hot ? { stroke: "#f0b73d", strokeWidth: 3 } : {};
  const color = paintOf(e.attributes?.color) || "#c9c4b4";
  if (e.kind === "wire") {
    const bend = Math.abs(q[1] - p[1]) > 4 ? 0 : -18;
    return <path d={`M${p[0]},${p[1]} Q${mx},${my + bend} ${q[0]},${q[1]}`} fill="none"
                 stroke={hot ? "#f0b73d" : color} strokeWidth={hot ? 5 : 4} strokeLinecap="round" />;
  }
  if (e.kind === "resistor") {
    return (
      <g>
        <line x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]} stroke="#9a9a9a" strokeWidth="2" />
        <rect x={Math.min(p[0], q[0]) + 6} y={my - 6} width={Math.abs(q[0] - p[0]) - 12} height="12" rx="5"
              fill="#d9c08c" {...glow} />
        <rect x={mx - 10} y={my - 6} width="3" height="12" fill="#7a4e2d" />
        <rect x={mx - 3} y={my - 6} width="3" height="12" fill="#c43b2f" />
        <rect x={mx + 4} y={my - 6} width="3" height="12" fill="#7a4e2d" />
      </g>
    );
  }
  if (e.kind === "led") {
    return (
      <g>
        <line x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]} stroke="#9a9a9a" strokeWidth="2" />
        <circle cx={mx} cy={my - 10} r="10" fill={color} fillOpacity="0.85" {...glow} />
        <text x={p[0]} y={p[1] + 16} fontSize="10" textAnchor="middle" fill="#cfd8d2">+</text>
      </g>
    );
  }
  if (e.kind === "battery") {
    return (
      <g>
        <line x1={p[0]} y1={p[1]} x2={p[0]} y2={p[1] - 12} stroke="#d8433b" strokeWidth="3" />
        <line x1={q[0]} y1={q[1]} x2={q[0]} y2={q[1] - 12} stroke="#262626" strokeWidth="3" />
        <rect x={Math.min(p[0], q[0]) - 8} y={p[1] - 36} width={Math.abs(q[0] - p[0]) + 16} height="24" rx="4"
              fill="#2f3a36" stroke={hot ? "#f0b73d" : "#7e8c85"} strokeWidth={hot ? 3 : 1} />
        <text x={p[0]} y={p[1] - 20} fontSize="11" textAnchor="middle" fill="#d8433b">+</text>
        <text x={q[0]} y={q[1] - 20} fontSize="11" textAnchor="middle" fill="#cfd8d2">−</text>
      </g>
    );
  }
  return null;
}

// Zoom on the area the whole build uses (all steps, so the view does not jump between steps).
function frameOf(build) {
  const pts = [];
  build.steps.forEach((s) => s.adds.forEach((e) => (pinsOf(e) || []).forEach((p) => pts.push(xy(p)))));
  if (!pts.length) return [0, 0, W, H];
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const minW = 13 * CELL, minH = 6.5 * CELL;
  let x0 = Math.min(...xs) - 2.5 * CELL, x1 = Math.max(...xs) + 2.5 * CELL;
  let y0 = Math.min(...ys) - 2.6 * CELL, y1 = Math.max(...ys) + 2.2 * CELL;
  if (x1 - x0 < minW) { const m = (x0 + x1) / 2; x0 = m - minW / 2; x1 = m + minW / 2; }
  if (y1 - y0 < minH) { const m = (y0 + y1) / 2; y0 = m - minH / 2; y1 = m + minH / 2; }
  x0 = Math.max(0, Math.min(x0, W - (x1 - x0))); y0 = Math.max(0, Math.min(y0, H - (y1 - y0)));
  return [x0, y0, Math.min(W, x1 - x0), Math.min(H, y1 - y0)];
}

/** Draws a breadboard build. `step` = show parts through that step, highlighting the ones added in it. */
export default function BoardViewer({ build, step, highlight = true, label = "Breadboard view of the build" }) {
  const last = step ?? build.steps.length;
  const drawn = [];
  let skipped = 0;
  for (const s of build.steps) {
    if (s.index > last) continue;
    for (const e of s.adds) {
      if (pinsOf(e)) drawn.push({ e, hot: highlight && step != null && s.index === step });
      else skipped += 1;
    }
  }
  const holes = [];
  for (let c = 1; c <= COLS; c += 1) for (let r = 0; r < ROWS; r += 1) holes.push([c, r]);
  return (
    <div className="vp-board">
      <svg viewBox={frameOf(build).join(" ")} role="img" aria-label={label}>
        <rect x="2" y={TOP - 4} width={W - 4} height={H - TOP + 2} rx="10" fill="#e9e6da" opacity="0.95" />
        <rect x={PAD - 10} y={TOP + PAD + 4 * CELL + 6} width={W - 2 * (PAD - 10)} height={GAP - 12 + 6} fill="#cfcabb" />
        {holes.map(([c, r]) => {
          const [x, y] = xy([c, r]);
          return <circle key={`${c}-${r}`} cx={x} cy={y} r="3.2" fill="#6b6a62" />;
        })}
        {drawn.map(({ e, hot }, i) => <Part key={i} e={e} hot={hot} />)}
      </svg>
      {skipped > 0 && <p className="vp-3d-note">{skipped} part{skipped === 1 ? "" : "s"} not drawn.</p>}
    </div>
  );
}
