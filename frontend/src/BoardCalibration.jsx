import { useState } from "react";

export default function BoardCalibration({ capture, boardType, columns, onSave, onClose }) {
  const [points, setPoints] = useState([]);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const labels = ["a1", `a${columns}`, `j${columns}`, "j1"];
  function pick(event) {
    if (points.length === 4 || saving) return;
    const rect = event.currentTarget.getBoundingClientRect();
    setPoints([...points, [
      (event.clientX - rect.left) * capture.width / rect.width,
      (event.clientY - rect.top) * capture.height / rect.height,
    ]]);
  }
  async function save() {
    setSaving(true);
    setError("");
    try {
      await onSave({ corners: points, image_size: [capture.width, capture.height], board: boardType });
      onClose();
    } catch (error) { setError(error.message); }
    finally { setSaving(false); }
  }
  return <section className="lv-calibration" aria-label="Map breadboard">
    <p>{points.length < 4 ? `Click the centre of hole ${labels[points.length]}.` : "Check the four marked holes, then save."} Keep the camera and board fixed.</p>
    <div className="lv-calibration-image" onClick={pick}>
      <img src={capture.src} alt="Frozen camera frame. Select a1, last a hole, last j hole, then j1." draggable="false" />
      {points.map(([x, y], index) => <span key={labels[index]} className="lv-calibration-point"
        style={{ left: `${100 * x / capture.width}%`, top: `${100 * y / capture.height}%` }}>{labels[index]}</span>)}
    </div>
    {error && <p role="alert">{error}</p>}
    <button type="button" disabled={points.length !== 4 || saving} onClick={save}>{saving ? "Saving…" : "Save board map"}</button>
    <button type="button" disabled={saving || !points.length} onClick={() => setPoints(points.slice(0, -1))}>Undo point</button>
    <button type="button" disabled={saving} onClick={onClose}>Cancel</button>
  </section>;
}
