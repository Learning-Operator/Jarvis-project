import {test} from "node:test";
import assert from "node:assert/strict";
import {captureSize,focusCameraTrack} from "./camera-frame.js";
test("camera frames preserve native resolution and never upscale",()=>{
 assert.deepEqual(captureSize(1280,720),{width:1280,height:720});
 assert.deepEqual(captureSize(1920,1080),{width:1920,height:1080});
 assert.deepEqual(captureSize(3840,2160),{width:1920,height:1080});
 assert.deepEqual(captureSize(1080,1920),{width:1080,height:1920});
 assert.deepEqual(captureSize(0,0),{width:0,height:0});
});

test("continuous focus is requested only when the camera supports it",async()=>{
 let applied;
 const track={getCapabilities:()=>({focusMode:["manual","continuous"],exposureMode:["continuous"],whiteBalanceMode:["manual"]}),applyConstraints:async(value)=>{applied=value;}};
 assert.equal(await focusCameraTrack(track),true);
 assert.deepEqual(applied,{advanced:[{focusMode:"continuous",exposureMode:"continuous"}]});
 assert.equal(await focusCameraTrack({}),false);
 assert.equal(await focusCameraTrack({getCapabilities:()=>({focusMode:["continuous"]}),applyConstraints:async()=>{throw new Error("unsupported");}}),false);
});
