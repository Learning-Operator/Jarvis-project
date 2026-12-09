import {test} from "node:test";
import assert from "node:assert/strict";
import {wantsDetail} from "./voice/requests.js";
test("natural elaboration requests receive the longer spoken reply budget",()=>{
 for(const text of ["Could you elaborate for me?","Elaborate","Break that down","I'm confused","I don't understand","Be more specific","Walk me through this"]) assert.equal(wantsDetail(text),true,text);
 for(const text of ["Is this right?","Next step","I attached it"]) assert.equal(wantsDetail(text),false,text);
});
