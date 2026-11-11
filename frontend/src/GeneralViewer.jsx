import { pretty } from "./paint.js";

// "Anything" projects have no geometry to draw, so show the parts instead: what the project uses,
// with this step's parts highlighted. (Honest: this is a parts view, not a picture of the result.)
export default function GeneralViewer({ build, step, label = "Parts for this project" }) {
  const totals = new Map();
  build.steps.forEach((s) => s.adds.forEach((e) => {
    const k = e.kind;
    const cur = totals.get(k) || { n: 0, hot: false, extra: false };
    cur.n += Number(e.attributes?.count) || 1;
    cur.extra = cur.extra || !!e.attributes?.extra;
    cur.hot = cur.hot || (step != null && s.index === step);
    totals.set(k, cur);
  }));
  return (
    <div className="vp-parts-view" role="img" aria-label={label}>
      <ul>
        {[...totals].map(([kind, t]) => (
          <li key={kind} className={`${t.hot ? "hot" : ""} ${t.extra ? "extra" : ""}`}>
            <b>{t.n}</b> {pretty(kind)}{t.extra && <small> not in photo</small>}
          </li>
        ))}
      </ul>
    </div>
  );
}
