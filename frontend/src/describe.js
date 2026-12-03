// Plain-language placement text for one part, by domain. A new domain adds a case here.
import { pretty } from "./paint.js";

export const partName = (e) => `${e.attributes?.color ? `${pretty(e.attributes.color)} ` : ""}${e.attributes?.value ? `${e.attributes.value} ` : ""}${pretty(e.kind)}`;

export function placeText(e, domain) {
  const [a, b, layer] = e.location || [];
  const at = e.attributes || {};
  if (domain === "objects3d") {
    const dir = { x: "lying left to right", y: "lying front to back", z: "standing upright" }[at.axis] || "";
    const [x, y, z] = e.location;
    return `${dir ? `${dir[0].toUpperCase()}${dir.slice(1)}. ` : ""}Lowest corner ${x} cm from the left edge, ${y} cm from the front edge, ${z === 0 ? "on the table" : `${z} cm above the table`}`;
  }
  if (domain === "anything") {
    const n = Number(at.count) || 1;
    return `${n} x ${pretty(e.kind)}${at.extra ? " (not in your photo)" : ""}`;
  }
  if (domain === "breadboard") {
    if (e.kind === "resistor") return `Column ${a} to column ${a + (Number(at.span) || 3)}, row ${b}`;
    if (e.kind === "led") {
      const [longCol, shortCol] = at.anode === "right" ? [a + 1, a] : [a, a + 1];
      return `Long leg in column ${longCol}, short leg in column ${shortCol}, row ${b}`;
    }
    if (e.kind === "wire") return `From column ${a}, row ${b} to column ${at.to_col}, row ${at.to_row}`;
    if (e.kind === "battery") return `Plus lead in column ${a}, row ${b}. Minus lead in column ${at.to_col}, row ${at.to_row}`;
    return `Column ${a}, row ${b}`;
  }
  const height = layer === 0 ? "on the table" : `${layer} plate${layer === 1 ? "" : "s"} up`;
  return `Column ${a}, row ${b}, ${height}${e.orientation ? `, turned ${e.orientation} degrees` : ""}`;
}
