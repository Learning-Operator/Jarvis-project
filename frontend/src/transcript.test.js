import {test} from "node:test";
import assert from "node:assert/strict";
import {appendTranscript,readTranscript,transcriptText} from "./transcript.js";
import {Vad} from "./voice/vad.js";
test("transcripts survive reopening, keep all turns and deduplicate poll replay", () => {
 const data=new Map(), store={getItem:(key)=>data.get(key)||null,setItem:(key,value)=>data.set(key,value)};
 const entries=Array.from({length:30},(_,index)=>({id:`session:${index}`,who:index%2?"jarvis":"you",text:`Turn ${index}`,at:"now"}));
 appendTranscript(store,entries);appendTranscript(store,entries);
 const reopened=readTranscript(store);
 assert.equal(reopened.length,30);assert.match(transcriptText(reopened),/Turn 0/);assert.match(transcriptText(reopened),/Turn 29/);
});
test("microphone keeps a normal clause pause in the same utterance", () => {
 const vad=new Vad();for(let i=0;i<15;i++) vad.push(.05);
 assert.equal(vad.active,true);
 for(let i=0;i<25;i++) assert.notEqual(vad.push(.0001),"end");
 for(let i=0;i<15;i++) vad.push(.04);
 assert.equal(vad.active,true);
 let ended=false;for(let i=0;i<40;i++) if(vad.push(.0001)==="end") ended=true;
 assert.equal(ended,true);
});
