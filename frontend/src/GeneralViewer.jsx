import { pretty } from "./paint.js";

export default function GeneralViewer({ build, step, label = "Parts for this project" }) {
  const totals = new Map();
  const steps = step == null ? build.steps : build.steps.filter((entry) => entry.index === step);
  for (const entry of steps) {
    for (const part of entry.adds) {
      const { color, size, material, extra, count } = part.attributes || {};
      const details = [color, size, material].filter(Boolean).map(pretty).join(" · ");
      const key = JSON.stringify([part.kind, details, !!extra]);
      const row = totals.get(key) || { kind: part.kind, details, extra, count: 0 };
      row.count += Number(count) || 1;
      totals.set(key, row);
    }
  }
  return (
    <div className="vp-parts-view" aria-label={label}>
      {totals.size ? (
        <ul>
          {[...totals].map(([key, row]) => (
            <li key={key} className={row.extra ? "extra" : ""}>
              <b>{row.count}×</b>
              <span>{pretty(row.kind)}{row.details && <small>{row.details}</small>}{row.extra && <small>Extra supply</small>}</span>
            </li>
          ))}
        </ul>
      ) : <p>No new parts for this step.</p>}
    </div>
  );
}
