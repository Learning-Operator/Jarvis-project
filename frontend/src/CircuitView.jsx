import { useState } from "react";
import "./circuit.css";
import { boardGeometry, issuesAt, partColor, stepStatus, wireColor, wirePath, PITCH } from "./circuit.js";

const ROWS = "abcdefghij";

function Board({ g }) {
  if (!g.columns) return null;
  const holes = [];
  for (let c = 1; c <= g.columns; c += 1) {
    for (const r of ROWS) {
      const p = g.holeXY(`${r}${c}`);
      holes.push(<rect key={`${r}${c}`} x={p.x - 2.5} y={p.y - 2.5} width={5} height={5} rx={1} className="cv-hole" />);
    }
    if (g.rails) {
      for (const r of ["t+", "t-", "b-", "b+"]) {
        const p = g.holeXY(`${r}${c}`);
        holes.push(<rect key={`${r}${c}`} x={p.x - 2.5} y={p.y - 2.5} width={5} height={5} rx={1} className="cv-hole" />);
      }
    }
  }
  const x0 = g.left + PITCH / 2;
  const x1 = g.left + g.boardWidth + PITCH / 2;
  const railLine = (row, cls) => {
    const y = g.rowY(row) + (row.endsWith("+") ? -7 : 7) * (row.startsWith("t") ? 1 : -1);
    return <line key={row} x1={x0} x2={x1} y1={y} y2={y} className={cls} />;
  };
  const gapY = (g.holeXY("e1").y + g.holeXY("f1").y) / 2;
  const labels = [];
  for (let c = 1; c <= g.columns; c += 1) {
    if (c === 1 || c % 5 === 0) {
      const p = g.holeXY(`a${c}`);
      labels.push(<text key={`n${c}`} x={p.x} y={p.y - 9} className="cv-colnum">{c}</text>);
    }
  }
  for (const r of ROWS) {
    const p = g.holeXY(`${r}1`);
    labels.push(<text key={`r${r}`} x={p.x - 11} y={p.y + 3} className="cv-colnum">{r}</text>);
  }
  return (
    <g>
      <rect x={x0 - 6} y={g.top - 14} width={g.boardWidth + 12} height={g.boardHeight} rx={8} className="cv-board" />
      <rect x={x0} y={gapY - 4} width={g.boardWidth} height={8} className="cv-gap" />
      {g.rails && [railLine("t+", "cv-rail-plus"), railLine("t-", "cv-rail-minus"),
        railLine("b-", "cv-rail-minus"), railLine("b+", "cv-rail-plus")]}
      {holes}
      {labels}
    </g>
  );
}

function OnBoardPart({ part, g, status }) {
  const legs = part.pins.filter((p) => p.hole).map((p) => ({ ...p, ...g.holeXY(p.hole) }));
  if (legs.length === 0) return null;
  const fill = partColor(part.color);
  const cls = `cv-part ${status}`;
  const title = <title>{`${part.label} (${part.id}): ${legs.map((l) => `${l.name} ${l.hole}`).join(", ")}`}</title>;
  if (legs.length === 2 && part.mount === "inline") {
    const [a, b] = legs;
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    const body = part.type === "led"
      ? <circle cx={mx} cy={my - 7} r={6.5} fill={fill} className="cv-body" />
      : <rect x={mx - 10} y={my - 4.5} width={20} height={9} rx={4} fill={fill} className="cv-body" />;
    return (
      <g className={cls}>
        {title}
        <path d={`M ${a.x} ${a.y} L ${mx} ${my - (part.type === "led" ? 7 : 0)} L ${b.x} ${b.y}`} className="cv-leg" />
        {body}
        {part.type === "led" && <text x={a.x} y={a.y + 11} className="cv-mark">+</text>}
        <text x={mx} y={my - (part.type === "led" ? 17 : 9)} className="cv-label">{part.id}</text>
      </g>
    );
  }
  const xs = legs.map((l) => l.x);
  const ys = legs.map((l) => l.y);
  const x = Math.min(...xs) - 6;
  const y = Math.min(...ys) - 6;
  const w = Math.max(...xs) - Math.min(...xs) + 12;
  const h = Math.max(...ys) - Math.min(...ys) + 12;
  return (
    <g className={cls}>
      {title}
      <rect x={x} y={y} width={w} height={h} rx={4} fill={fill} className="cv-body cv-block" />
      {legs.map((l) => <circle key={l.name} cx={l.x} cy={l.y} r={2.2} className="cv-pin" />)}
      <text x={x + w / 2} y={y - 4} className="cv-label">{part.id}</text>
    </g>
  );
}

function OffBoardPart({ box, status }) {
  return (
    <g className={`cv-part ${status}`}>
      <rect x={box.x} y={box.y} width={box.width} height={box.height} rx={6} fill={partColor(box.color)} className="cv-offboard" />
      <text x={box.x + 8} y={box.y + 15} className="cv-offlabel">{box.label}</text>
      {box.pins.map((pin, i) => (
        <g key={pin}>
          <text x={box.x + box.width - 8} y={box.y + 30 + i * PITCH} className="cv-pinlabel">{pin}</text>
          <circle cx={box.x + box.width} cy={box.y + 26 + i * PITCH} r={3} className="cv-pin" />
        </g>
      ))}
    </g>
  );
}

export default function CircuitView({ view, step: fixedStep, title = "Wiring" }) {
  const total = view?.steps?.length || 0;
  const [chosen, setChosen] = useState(total);
  if (!view) return null;
  const step = fixedStep ?? chosen;
  const g = boardGeometry(view);
  const current = view.steps.find((s) => s.index === step);
  const issues = issuesAt(view, step);
  return (
    <section className="cv-shell" aria-label="Circuit wiring">
      <div className="cv-head">
        <h3 className="vp-group">{title}</h3>
        {fixedStep == null && total > 0 && (
          <label className="cv-step">
            <span>{current ? `Step ${step}: ${current.title}` : "Finished circuit"}</span>
            <input type="range" min={1} max={total} value={step} onChange={(e) => setChosen(Number(e.target.value))}
                   aria-label="Show the board after step" />
          </label>
        )}
      </div>
      <div className="cv-frame">
        <svg viewBox={`0 0 ${g.width} ${g.height}`} role="img"
             aria-label={`Breadboard after step ${step}: parts and jumper wires`}>
          <Board g={g} />
          {g.boxes.map((box) => <OffBoardPart key={box.id} box={box} status={stepStatus(box.step, step)} />)}
          {view.parts.filter((p) => p.mount !== "offboard").map((p) => (
            <OnBoardPart key={p.id} part={p} g={g} status={stepStatus(p.step, step)} />
          ))}
          {view.wires.map((w) => {
            const a = g.endXY(w.from);
            const b = g.endXY(w.to);
            if (!a || !b) return null;
            return (
              <g key={w.id} className={`cv-wire ${stepStatus(w.step, step)}`}>
                <title>{`${w.color} jumper ${w.id}`}</title>
                <path d={wirePath(a, b)} stroke={wireColor(w.color)} />
                <circle cx={a.x} cy={a.y} r={2.6} fill={wireColor(w.color)} />
                <circle cx={b.x} cy={b.y} r={2.6} fill={wireColor(w.color)} />
              </g>
            );
          })}
        </svg>
      </div>
      <p className="vp-caption">
        Parts sharing a numbered column (rows a–e, or f–j) are connected. Highlighted: what this step adds.
      </p>
      {issues.length > 0 && (
        <ul className="cv-issues">
          {issues.map((i, n) => <li key={n} className={i.severity}>{i.message}</li>)}
        </ul>
      )}
      {view.firmware && fixedStep == null && (
        <details className="tp-json">
          <summary>Arduino sketch</summary>
          <pre>{view.firmware.sketch}</pre>
        </details>
      )}
    </section>
  );
}
