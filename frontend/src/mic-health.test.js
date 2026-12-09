import {test} from "node:test";
import assert from "node:assert/strict";
import {watchMicrophone} from "./voice/mic-health.js";
function fixture() {
 const context=new EventTarget(),track=new EventTarget(),node=new EventTarget(),page=new EventTarget();
 Object.assign(context,{state:"running",resume:async()=>{context.state="running";}});
 Object.assign(track,{readyState:"live",muted:false});page.visibilityState="visible";
 const states=[],errors=[];
 const close=watchMicrophone({context,track,node,page,onState:s=>states.push(s),onDisconnected:e=>errors.push(e)});
 return {context,track,node,page,states,errors,close};
}
test("ended microphone reports once and intentional cleanup does not reconnect",()=>{
 const f=fixture();try {f.track.dispatchEvent(new Event("ended"));f.track.dispatchEvent(new Event("ended"));assert.equal(f.errors.length,1);}finally {f.close();}
 const g=fixture();g.close();g.track.dispatchEvent(new Event("ended"));assert.equal(g.errors.length,0);
});
test("suspended audio is resumed without waiting for another voice request",async()=>{
 const f=fixture();let attempts=0;
 f.context.resume=async()=>{attempts++;f.context.state="running";};
 try {f.context.state="suspended";f.context.dispatchEvent(new Event("statechange"));await Promise.resolve();assert.equal(attempts,1);assert.equal(f.context.state,"running");}finally {f.close();}
});
test("audio worklet failure is detected instead of leaving a silent live indicator",()=>{
 const f=fixture();try {f.node.dispatchEvent(new Event("processorerror"));assert.equal(f.errors.length,1);}finally {f.close();}
});
test("temporary mute followed by unmute is reported without disconnecting",()=>{
 const f=fixture();try {f.track.muted=true;f.track.dispatchEvent(new Event("mute"));f.track.muted=false;f.track.dispatchEvent(new Event("unmute"));assert.deepEqual(f.states,["muted","running"]);assert.equal(f.errors.length,0);}finally {f.close();}
});
