export function referenceData(step) {
  try {return JSON.parse((step.reference || "").split("\n")[0]);} catch {return {};}
}
export function stepReview(step) {return referenceData(step).review_required === true;}
export function applyGuideEdits(build, edits) {
  const updated = JSON.parse(JSON.stringify(build));
  updated.steps = updated.steps.map((step) => {
    const edit = edits[step.index];
    if (!edit) return step;
    if (!edit.instruction?.trim() || !edit.expected_result?.trim()) throw new Error(`Step ${step.index} needs an action and visible result.`);
    const data = referenceData(step);
    const partLookup = new Map();
    for (const entry of updated.steps) {
      for (const row of referenceData(entry).uses || []) partLookup.set(row.source_id,row);
    }
    for (const row of updated.meta?.unassigned_parts || []) partLookup.set(row.source_id,row);
    const anchorChanged = edit.anchor_source_id && edit.anchor_source_id !== data.connection?.anchor_source_id;
    const movingChanged = edit.moving_source_id && edit.moving_source_id !== data.connection?.moving_source_id;
    const changed = edit.order_changed || anchorChanged || movingChanged || edit.instruction.trim() !== step.instruction || edit.expected_result.trim() !== step.expected_result;
    if (changed) {
      data.review_required = true; data.review_status = "edited";
      if (edit.order_changed) data.review_issues = ["Step order changed; check the dependency and connection with the real parts."];
      const isConnection=step.action_type === "assembly" || Boolean(data.connection?.moving_source_id && data.connection?.anchor_source_id && data.connection.moving_source_id!==data.connection.anchor_source_id && partLookup.has(data.connection.anchor_source_id));
      const moving=isConnection ? edit.moving_source_id || data.connection?.moving_source_id : "";
      const anchor=isConnection ? edit.anchor_source_id || data.connection?.anchor_source_id : "";
      data.connection={moving_source_id:moving,anchor_source_id:anchor,user_instruction:edit.instruction.trim()};
      if (moving && anchor) {
        if (moving === anchor || !partLookup.has(moving) || !partLookup.has(anchor)) throw new Error(`Step ${step.index} needs two different available parts.`);
        data.uses=[partLookup.get(moving),partLookup.get(anchor)];
      }
    }
    if (edit.reviewed) {data.review_required = false; data.review_status = "user_reviewed"; data.review_issues = []; data.reviewed_at = new Date().toISOString();}
    return {...step, instruction:edit.instruction.trim(), expected_result:edit.expected_result.trim(),
      reference:JSON.stringify(data)};
  });
  const pending = updated.steps.some(stepReview);
  const incomplete = Boolean(updated.meta?.incomplete_target || updated.meta?.unassigned_parts?.length);
  updated.meta = {...updated.meta, review_pending:pending, guide_status:pending ? "needs_review" : incomplete ? "partial" : "photo_draft",
    review_issues:pending ? updated.meta?.review_issues || [] : [], incomplete_target:incomplete, edited_at:new Date().toISOString()};
  return updated;
}
export function stepAnnouncement(step) {
  if (!stepReview(step)) return step.spoken_instruction || step.instruction;
  const reference=referenceData(step);
  const issue=reference.review_issues?.[0] || "The attachment point has not been established.";
  const fallback="Show the two mating faces together so I can resolve this join.";
  const question=reference.fit_check && !/\b(press|push|snap|squeeze|force|slide)\b/i.test(reference.fit_check) ? reference.fit_check : fallback;
  return question;
}
