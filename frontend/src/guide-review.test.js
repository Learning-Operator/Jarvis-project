import {test} from "node:test";
import assert from "node:assert/strict";
import {applyGuideEdits,stepReview,referenceData,stepAnnouncement} from "./guide-review.js";
import {planFromBuild} from "./live.js";
const rows=[{source_id:"body",kind:"lego_assembly",attributes:{description:"cockpit chassis"}},{source_id:"rear",kind:"lego_assembly",attributes:{description:"rear shell"}},{source_id:"fin",kind:"slope",attributes:{description:"fin"}}];
const make=()=>({build_id:"photo_original_guide",name:"Car",domain:"anything",meta:{review_pending:true,visual_context:[{id:"original-photo"}]},steps:[
 {index:1,action_type:"setup",instruction:"Place chassis.",expected_result:"Chassis lies flat.",adds:[],reference:JSON.stringify({uses:rows.slice(0,2)})},
 {index:2,action_type:"assembly",instruction:"Attach fin to rear.",expected_result:"Fin on rear.",adds:[],reference:JSON.stringify({uses:rows,review_required:true,review_issues:["Wrong parent"],connection:{moving_source_id:"fin",anchor_source_id:"rear"}})}]});
test("editing a disputed join updates its part binding without claiming camera completion",()=>{
 const build=applyGuideEdits(make(),{2:{instruction:"Attach fin to cockpit chassis.",expected_result:"Fin seated on cockpit.",moving_source_id:"fin",anchor_source_id:"body",reviewed:true}});
 const data=referenceData(build.steps[1]);
 assert.equal(data.connection.anchor_source_id,"body");assert.equal(data.review_status,"user_reviewed");
 assert.equal(stepReview(build.steps[1]),false);assert.equal(build.meta.review_pending,false);
 assert.equal(data.uses[1].source_id,"body");assert.deepEqual(data.review_issues,[]);
 const stored=JSON.parse(JSON.stringify(planFromBuild(build)));
 assert.deepEqual(stored.meta.visual_context,[{id:"original-photo"}]);
 assert.equal(stored.steps[1].instruction,"Attach fin to cockpit chassis.");
 assert.equal(stored.steps[1].expected_result,"Fin seated on cockpit.");
 assert.equal("completed" in stored.steps[1],false);
});
test("an unreviewed edit stays flagged and cannot be announced as a checked action",()=>{
 const build=applyGuideEdits(make(),{2:{instruction:"Move fin.",expected_result:"Fin rests here.",reviewed:false}});
 assert.equal(stepReview(build.steps[1]),true);assert.equal(build.meta.review_pending,true);
 assert.doesNotMatch(stepAnnouncement(build.steps[1]),/uncertain|needs review|Wrong parent/i);
 assert.match(stepAnnouncement(build.steps[1]),/mating faces/);
 assert.deepEqual(referenceData(build.steps[1]).review_issues,["Wrong parent"]);
});
test("a setup action can be edited without inventing an attachment parent",()=>{
 const build=applyGuideEdits(make(),{1:{instruction:"Place chassis flat.",expected_result:"Wheels touch table.",reviewed:true}});
 assert.equal(build.steps[0].instruction,"Place chassis flat.");
 assert.throws(()=>applyGuideEdits(make(),{2:{instruction:"",expected_result:"x",reviewed:true}}));
});
