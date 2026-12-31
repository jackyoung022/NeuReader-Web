import test from "node:test";
import assert from "node:assert/strict";
import {validateFrontendManifest,validatePrepared,FRONTEND_VERSION,FRONTEND_FILES} from "../src/frontend-bridge.js";
import {MODEL_REVISION,RUNTIME_VERSION} from "../src/model.js";
import {buildPromptBranches,guidance,gapProbabilities,guidanceStats} from "../src/prompt-conditioning.js";
const model={d:2,xdim:96,zdim:2,events:111,table:200,eventBase:10,eventW:new Float32Array(222),eventB:new Float32Array(111)};
function prepared(){
  return {text:"你好。",language:"zh",voice:"mei",prompt:{normalized:"ni3 hao3.",voiceNormalized:"example",prefix:Int32Array.of(1,2),text:Int32Array.of(3,4,5,6),voiceText:2,wordCount:2,maxFrames:128,typicalFrames:20},
    reference:{frames:3,width:96,stream:Int32Array.of(-1,2,14,-1,7,12,-1),x:Float32Array.from({length:288},(_,i)=>i/100),y:new Float32Array(1536)},
    settings:{temperature:.3,textGuidance:1,voiceGuidance:.3,refGap:true,durationFloor:8,eventTemperature:1,flowSteps:4,maxFrameCap:375},
    units:[{text:"ni3",spoken:true},{text:"hao3.",spoken:true}]};
}
test("frontend manifest requires distinct verified ABI and three exact files",()=>{
  const m={runtimeVersion:RUNTIME_VERSION,modelRevision:MODEL_REVISION,backend:"wasm",variant:"frontend",maxThreads:1,frontendVersion:FRONTEND_VERSION,files:FRONTEND_FILES,identity:"a".repeat(64)};
  assert.equal(validateFrontendManifest(m),m);assert.throws(()=>validateFrontendManifest({...m,variant:"single"}));assert.throws(()=>validateFrontendManifest({...m,files:["frontend.mjs"]}));
});
test("official prompt conditions preserve prefix, BOS, event/frame order, and stop at last reference END",()=>{
  const p=prepared(),b=buildPromptBranches(model,p);
  assert.deepEqual(b.voiceLess.map(e=>e.kind==="bos"?"bos":e.id),[1,2,3,4,5,6,"bos"]);
  assert.deepEqual(b.conditioned.slice(7).map(e=>e.kind==="frame"?"frame":e.id),["frame",2,14,"frame",7]);
  assert.equal(b.lastEndIndex,4);assert.equal(b.referenceFrames,2);assert.equal(b.endSlot,1);
  assert.deepEqual(b.conditioned[10].values,p.reference.x.slice(96,192));
});
test("frontend rejects missing units, wrong dimensions, invalid reference events and nonfinite values",()=>{
  for(const mutate of [p=>p.units.pop(),p=>p.reference.x=new Float32Array(1),p=>p.reference.stream[0]=120,p=>p.reference.x[1]=NaN,p=>p.settings.flowSteps=8]){
    const p=prepared();mutate(p);assert.throws(()=>validatePrepared(p));
  }
});
test("CFG and official reference gap distribution preserve 101 durations including zero",()=>{
  assert.ok(Math.abs(guidance(Float32Array.of(2),Float32Array.of(1),.3)[0]-2.3)<1e-6);
  const logits=new Float32Array(111);logits[10]=1;
  const dist=gapProbabilities(logits,1);
  assert.equal(dist.length,101);assert.ok(Math.abs(dist.reduce((a,b)=>a+b,0)-1)<1e-6);assert.ok(dist[0]>dist[1]);
  assert.throws(()=>gapProbabilities(new Float32Array(110),1));
  const c={z:Float32Array.of(1,1),logits:new Float32Array(111)},v={z:Float32Array.of(0,0),logits:new Float32Array(111)};
  const s=guidanceStats(model,c,v,{voiceGuidance:.3,eventTemperature:1});assert.equal(s.gap.length,101);
});
