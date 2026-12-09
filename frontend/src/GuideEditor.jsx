import {useEffect,useState} from "react";
import {applyGuideEdits,referenceData,stepReview} from "./guide-review.js";

export default function GuideEditor({guide,onSave}) {
  const [expanded,setExpanded]=useState(false);
  useEffect(()=>setExpanded(false),[guide]);
  const [edits,setEdits]=useState({});
  const [note,setNote]=useState("");
  const [order,setOrder]=useState(null);
  const ordered=order ? order.map((index)=>guide.steps.find((step)=>step.index===index)) : guide.steps;
  function move(position,delta) {
    const ids=ordered.map((step)=>step.index), other=position+delta;
    if(other<0 || other>=ids.length)return;
    const changed=[ordered[position],ordered[other]];
    [ids[position],ids[other]]=[ids[other],ids[position]];setOrder(ids);
    setEdits((all)=>{
      const result={...all};
      for(const step of changed) result[step.index]={instruction:step.instruction,expected_result:step.expected_result || step.instruction,
        ...all[step.index],reviewed:false,order_changed:true};
      return result;
    });
  }
  return <details className="vp-guide-editor" open={expanded} onToggle={(event)=>setExpanded(event.currentTarget.open)}>
    <summary>Review and edit guide</summary>
    <p className="lede">Correct the action, part connection and visible result. Checked steps can then use automatic camera verification.</p>
    {ordered.map((step,position) => {
      const data=referenceData(step);
      const value=edits[step.index] || {instruction:step.instruction,expected_result:step.expected_result || step.instruction,
        reviewed:data.review_status === "user_reviewed",moving_source_id:data.connection?.moving_source_id || "",anchor_source_id:data.connection?.anchor_source_id || ""};
      const set=(patch)=>setEdits((all)=>({...all,[step.index]:{...value,...patch}}));
      const choices=new Map();
      for(const previous of guide.steps)
        for(const part of referenceData(previous).uses || []) choices.set(part.source_id,part);
      for(const part of guide.meta?.unassigned_parts || []) choices.set(part.source_id,part);
      const connection=Boolean(data.connection && choices.has(value.moving_source_id) && choices.has(value.anchor_source_id) && value.moving_source_id!==value.anchor_source_id);
      const options=[...choices].map(([id,part])=><option key={id} value={id}>{part.attributes?.description || `${part.attributes?.color || ""} ${part.kind}`.replaceAll("_"," ")}</option>);
      return <section key={step.index} className="vp-guide-edit-step">
        <h3>Step {position+1} · {step.title || "Assembly action"}</h3>
        <div className="vp-actions"><button type="button" className="vp-ghost" disabled={position===0} onClick={()=>move(position,-1)}>Move earlier</button><button type="button" className="vp-ghost" disabled={position===ordered.length-1} onClick={()=>move(position,1)}>Move later</button></div>
        {stepReview(step) && <p className="vp-warn">Needs review: {(data.review_issues || []).join(" ")}</p>}
        <label>Action<textarea rows={2} value={value.instruction} onChange={(event)=>set({instruction:event.target.value,reviewed:false})}/></label>
        {connection && <div>
          <label>Moving piece<select value={value.moving_source_id} onChange={(event)=>set({moving_source_id:event.target.value,reviewed:false})}>{options}</select></label>
          <label>Attaches to<select value={value.anchor_source_id} onChange={(event)=>set({anchor_source_id:event.target.value,reviewed:false})}>{options}</select></label>
        </div>}
        <label>Visible result<textarea rows={2} value={value.expected_result} onChange={(event)=>set({expected_result:event.target.value,reviewed:false})}/></label>
        <label><input type="checkbox" checked={value.reviewed} onChange={(event)=>set({reviewed:event.target.checked})}/> I checked this step with the real parts</label>
      </section>;
    })}
    <button type="button" className="vp-go" onClick={()=>{
      try {
        const updated=applyGuideEdits(guide,edits);
        if(order) updated.steps=order.map((index)=>updated.steps.find((step)=>step.index===index)).map((step,index)=>({...step,index:index+1}));
        onSave(updated);setEdits({});setOrder(null);
        setNote(updated.meta.review_pending ? "Saved. Some connections still need review." : "Reviewed guide saved.");
      } catch(error) {setNote(error.message);}
    }}>Save guide edits</button>
    {note && <p role="status">{note}</p>}
  </details>;
}
