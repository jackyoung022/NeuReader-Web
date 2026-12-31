import test from "node:test";
import assert from "node:assert/strict";
import {webgpuRuntimeIdentity,GPU_READER_VERSION} from "../src/webgpu-reader-config.js";
import {runtimeMode,recommendedMode,fetchModeManifest} from "../src/runtime-config.js";
import {splitReaderRange,alignReaderFragment,fragmentNeedsSplit} from "../src/webgpu-reader-segments.js";
import {MODEL_REVISION,RUNTIME_VERSION} from "../src/model.js";
import {FRONTEND_VERSION,FRONTEND_FILES} from "../src/frontend-bridge.js";
import {createDecoderResources} from "../src/webgpu-decoder.js";
import {NeuralSpeech} from "../src/engines.js";
test("GPU audio cache identity versions the actual frontend without reusing WASM identity",async()=>{
  const frontend="a".repeat(64),id=await webgpuRuntimeIdentity(frontend);
  assert.match(id,/^[0-9a-f]{64}$/);assert.notEqual(id,frontend);assert.equal(id,await webgpuRuntimeIdentity(frontend));assert.notEqual(id,await webgpuRuntimeIdentity("b".repeat(64)));
  await assert.rejects(webgpuRuntimeIdentity("bad"));
  assert.equal(recommendedMode({single:true,multi:true,gpu:true,cores:16}),"wasm-mt4");
  assert.equal(recommendedMode({single:true,multi:true,gpu:true,preferred:"webgpu"}),"webgpu");
});
test("GPU runtime descriptor validates frontend ABI and keeps identities separate",async()=>{
  const before=globalThis.fetch;
  globalThis.fetch=async()=>Response.json({backend:"wasm",variant:"frontend",runtimeVersion:RUNTIME_VERSION,modelRevision:MODEL_REVISION,frontendVersion:FRONTEND_VERSION,maxThreads:1,files:FRONTEND_FILES,identity:"a".repeat(64)});
  try{const m=await fetchModeManifest(runtimeMode("webgpu"),RUNTIME_VERSION,MODEL_REVISION);assert.equal(m.backend,"webgpu");assert.equal(m.readerVersion,GPU_READER_VERSION);assert.equal(m.threads,0);assert.notEqual(m.identity,m.frontendIdentity);}finally{globalThis.fetch=before;}
});
test("reader range split preserves every source character and avoids numeric and Latin spans",()=>{
  for(const text of ["清晨的阳光照进书房。我们打开一本书，安静地阅读。","日期2026年12月30日，温度为18.5度。","请打开Chrome然后学习AI。","𠮷野的花朵在窗前开放。"]){
    const ranges=splitReaderRange(text);assert.ok(ranges);assert.equal(ranges.map(r=>text.slice(r.start,r.end)).join(""),text);
    const i=ranges[0].end;for(const token of ["2026年12月30日","18.5度","Chrome","AI","𠮷"]){const a=text.indexOf(token);if(a>=0)assert.ok(i<=a||i>=a+token.length,token);}
  }
  assert.equal(splitReaderRange("2026.12345"),null);
  const text="前文。清晨的阳光照进书房。我们打开一本书。";const halves=splitReaderRange(text,{start:3,end:text.length});
  assert.equal(halves.map(r=>text.slice(r.start,r.end)).join(""),text.slice(3));
  assert.equal(fragmentNeedsSplit({prompt:{typicalFrames:45,wordCount:10}}),true);
  assert.equal(fragmentNeedsSplit({prompt:{typicalFrames:25,wordCount:9}}),false);
});
test("reader fragment timestamps come from actual event slots with source/audio offsets",()=>{
  const prepared={units:[{text:"qing1",spoken:true},{text:"chen2.",spoken:true},{text:".",spoken:false}]},g={unitTiming:[{startSlot:8,endSlot:18},{startSlot:18,endSlot:26}]};
  const a=alignReaderFragment("清晨。",prepared,g,.36,7,2);
  assert.equal(a.rawWordCount,2);assert.deepEqual(a.timings.map(x=>[x.at,x.len]),[[7,1],[8,1]]);assert.equal(a.timings[0].start,2);assert.equal(a.timings[1].start,2.2);
  assert.equal(alignReaderFragment("2026年",prepared,g,.36).timings.length,0);
  assert.throws(()=>alignReaderFragment("清晨",prepared,{unitTiming:g.unitTiming.slice(0,1)},.36),/不一致/);
});
test("shared decoder resources destroy weights once and release all cached pipelines",()=>{
  const r=createDecoderResources();let freed=0;r.weights.set("x",{destroy(){freed++;}});r.pipelines.set("p",{});r.converted.set("x",Float32Array.of(1));r.destroy();r.destroy();assert.equal(freed,1);assert.equal(r.weights.size+r.pipelines.size+r.converted.size,0);assert.equal(r.closed,true);
});
test("GPU worker protocol rejects a purported synthesis from another backend",async()=>{
  const workerBefore=globalThis.Worker,navBefore=Object.getOwnPropertyDescriptor(globalThis,"navigator");
  Object.defineProperty(globalThis,"navigator",{value:{gpu:{}},configurable:true});
  class MockWorker{
    postMessage(r){queueMicrotask(()=>this.onmessage({data:{type:"result",id:r.id,data:r.type==="init"?{backend:"webgpu",identity:"gpu"}:{metrics:{backend:"wasm"},init:{identity:"gpu"}}}}));}
    terminate(){}
  }
  globalThis.Worker=MockWorker;
  try{const s=new NeuralSpeech();await assert.rejects(s.synthesize("你好",{device:"webgpu"},false),/身份不匹配/);s.disposeWorker();}
  finally{globalThis.Worker=workerBefore;Object.defineProperty(globalThis,"navigator",navBefore);}
});
