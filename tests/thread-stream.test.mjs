import test from "node:test";
import assert from "node:assert/strict";
import {runtimeMode,supportsThreads,validateModeManifest} from "../src/runtime-config.js";
import {StreamingPlayer} from "../src/stream-player.js";
import {NeuralSpeech} from "../src/engines.js";
import {makeQ8Probe,q8Reference} from "../src/webgpu-probe.js";
import {CHINESE_CASES} from "../src/benchmark.js";
import {MODEL_REVISION,RUNTIME_VERSION} from "../src/model.js";
const manifest={runtimeVersion:RUNTIME_VERSION,modelRevision:MODEL_REVISION,backend:"wasm",identity:"a".repeat(64)};
test("legacy baseline, explicit pthread modes, and isolation check",async()=>{
  assert.equal(runtimeMode("wasm").threads,1);assert.equal(runtimeMode("wasm-mt2").directory,"neutts-runtime-mt");assert.equal(runtimeMode("wasm-mt4").threads,4);
  assert.equal(runtimeMode("webgpu").directory,"neutts-frontend");assert.equal(runtimeMode("webgpu").threads,0);assert.throws(()=>runtimeMode("bad"),/未知/);
  assert.equal(supportsThreads({crossOriginIsolated:true,SharedArrayBuffer}),true);
  assert.equal(supportsThreads({crossOriginIsolated:false,SharedArrayBuffer}),false);
  assert.equal(supportsThreads({crossOriginIsolated:true}),false);
  assert.equal(validateModeManifest(manifest,runtimeMode("wasm"),RUNTIME_VERSION,MODEL_REVISION),manifest);
  assert.throws(()=>validateModeManifest(manifest,runtimeMode("wasm-mt2"),RUNTIME_VERSION,MODEL_REVISION),/线程/);
  assert.throws(()=>validateModeManifest({...manifest,variant:"pthread",maxThreads:2},runtimeMode("wasm-mt4"),RUNTIME_VERSION,MODEL_REVISION),/线程/);
  assert.doesNotThrow(()=>validateModeManifest({...manifest,variant:"pthread",maxThreads:4},runtimeMode("wasm-mt4"),RUNTIME_VERSION,MODEL_REVISION));
  await assert.rejects(new NeuralSpeech().initialize("wasm-mt4"),/跨域隔离/);
});
// Mock audio clock only for scheduler unit tests, never reported as inference.
function fakeContext(){
  const sources=[];return {currentTime:0,destination:{},sources,createBuffer(_channels,n,rate){return {duration:n/rate,copyToChannel(){}};},createBufferSource(){const source={playbackRate:{},connect(){},disconnect(){},start(t){this.when=t;},stop(){this.stopped=true;}};sources.push(source);return source;}};
}
test("stream schedules contiguous source chunks and waits for complete audio",async()=>{
  const c=fakeContext(),starts=[],boundaries=[];const p=new StreamingPlayer(c,{onPlaying:v=>starts.push(v),onBoundary:(...args)=>boundaries.push(args)});
  try{
    p.push(new Float32Array(3600));assert.equal(c.sources.length,0);
    p.push(new Float32Array(3600));assert.equal(c.sources.length,2);assert.equal(starts.length,1);assert.equal(starts[0].streaming,true);
    assert.ok(Math.abs(c.sources[1].when-c.sources[0].when-.15)<1e-10);
    c.currentTime=.5;p.push(new Float32Array(2400));assert.equal(p.underruns,1);
    p.finish({pcm:new Float32Array(9600),timings:[]});
    c.currentTime=1;for(const source of c.sources)source.onended();
    assert.equal((await p.done).underruns,1);assert.deepEqual(boundaries.at(-1),[-1,0,1]);
  }finally{p.cancel();}
});
test("cache hit, cancellation, and invalid stream are handled safely",async()=>{
  const c=fakeContext(),starts=[];const p=new StreamingPlayer(c,{onPlaying:v=>starts.push(v)});
  try{assert.throws(()=>p.push(Float32Array.from([NaN])),/无效/);p.finish({pcm:new Float32Array(2000),timings:[],cacheHit:true});assert.equal(starts[0].cacheHit,true);p.cancel();assert.equal(c.sources[0].stopped,true);await assert.rejects(p.done,/已停止/);}finally{p.cancel();}
});
test("quality cases are reproducible, short Chinese examples on official voices",()=>{
  assert.equal(CHINESE_CASES.length,4);assert.equal(new Set(CHINESE_CASES.map(c=>c.id)).size,4);
  for(const c of CHINESE_CASES){assert.match(c.text,/\p{Script=Han}/u);assert.ok(c.text.length<=80);assert.ok(c.review);assert.match(c.voice,/^(mei|wei|hao)$/);}
});

test("Q8 probe CPU reference decodes signed packed bytes and block scales",()=>{
  const fixture={rows:1,cols:32,block:32,packed:new Uint32Array(8).fill(0xff807f01),scales:Float32Array.of(.5),input:new Float32Array(32).fill(1)};
  assert.equal(q8Reference(fixture)[0],-4);const sample=makeQ8Probe({rows:2,cols:32,block:32});assert.equal(q8Reference(sample).length,2);
});
test("actual fragment timing metadata enables highlight before the whole utterance finishes",async()=>{
  const c=fakeContext(),boundaries=[];const p=new StreamingPlayer(c,{onBoundary:(...args)=>boundaries.push(args)});
  try{
    p.push(new Float32Array(12000),{sourceLength:10,timings:[{at:1,len:1,start:0,end:.3}]});
    c.currentTime=.18;p.tick();assert.equal(boundaries.at(-1)[0],1);assert.equal(boundaries.at(-1)[1],1);
    assert.throws(()=>p.push(new Float32Array(2400),{sourceLength:10,timings:[{at:4,len:1,start:0,end:.1}]}),/时间戳/);
    p.push(new Float32Array(12000),{sourceLength:10,timings:[{at:5,len:1,start:.5,end:.8}]});
    c.currentTime=.68;p.tick();assert.equal(boundaries.at(-1)[0],5);
    p.finish({pcm:new Float32Array(24000),timings:[{at:1,len:1,start:0,end:.3},{at:5,len:1,start:.5,end:.8}]});
  }finally{p.cancel();}
});
