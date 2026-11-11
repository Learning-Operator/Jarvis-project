// Plain-language placement text for one part, by domain. A new domain adds a case here.
import { pretty } from "./paint.js";

const named = (e) => `${e.attributes?.color ? `${pretty(e.attributes.color)} ` : ""}${e.attributes?.value ? `${e.attributes.value} ` : ""}${pretty(e.kind)}`;

export function placeText(e, domain) {
  const [a, b, layer] = e.location || [];
  const at = e.attributes || {};
  if (domain === "objects3d") {
    const dir = { x: "lying left to right", y: "lying front to back", z: "standing upright" }[at.axis] || "";
    const [x, y, z] = e.location;
    return `${named(e)}, ${dir}: lowest corner ${x} cm from the left edge, ${y} cm from the front edge, ${z === 0 ? "on the table" : `${z} cm above the table`}`;
  }
  if (domain === "anything") {
    const n = Number(at.count) || 1;
    return `${n} x ${pretty(e.kind)}${at.extra ? " (not in your photo)" : ""}`;
  }
  if (domain === "breadboard") {
    if (e.kind === "resistor") return `${named(e)}: column ${a} to column ${a + (Number(at.span) || 3)}, row ${b}`;
    if (e.kind === "led") {
      const [longCol, shortCol] = at.anode === "right" ? [a + 1, a] : [a, a + 1];
      return `${named(e)}: long leg in column ${longCol}, short leg in column ${shortCol}, row ${b}`;
    }
    if (e.kind === "wire") return `${named(e)}: from column ${a}, row ${b} to column ${at.to_col}, row ${at.to_row}`;
    if (e.kind === "battery") return `${named(e)}: plus lead in column ${a}, row ${b}; minus lead in column ${at.to_col}, row ${at.to_row}`;
    return `${named(e)}: column ${a}, row ${b}`;
  }
  const height = layer === 0 ? "on the table" : `${layer} plate${layer === 1 ? "" : "s"} up`;
  return `${named(e)}: column ${a}, row ${b}, ${height}${e.orientation ? `, turned ${e.orientation} degrees` : ""}`;
}
