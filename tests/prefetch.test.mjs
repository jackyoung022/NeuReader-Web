import test from "node:test";
import assert from "node:assert/strict";
import {PCMRelay} from "../src/pcm-relay.js";
import {recommendedMode} from "../src/runtime-config.js";
import {NeuralSpeech} from "../src/engines.js";
import {CONTINUOUS_CASES} from "../src/benchmark.js";
test("joining active prefetch replays real PCM prefix once, then live chunks",async()=>{
  const relay=new PCMRelay(),seen=[];let complete;
  relay.promise=new Promise(resolve=>complete=resolve);
  relay.publish(Float32Array.of(.25,.5));
  const result=relay.join(chunk=>seen.push(...chunk));
  relay.publish(Float32Array.of(.75));complete({cacheHit:false});
  assert.deepEqual(await result,{cacheHit:false});assert.deepEqual(seen,[.25,.5,.75]);assert.equal(relay.samples,3);assert.equal(relay.listeners.size,0);
  assert.throws(()=>relay.publish(new Float32Array(31*24000)),/长度/);
});
test("prefetch is sequential, bounded and canceled on stop",async()=>{
  const speech=new NeuralSpeech(),seen=[];let release;const wait=new Promise(resolve=>release=resolve);
  speech.prefetch=async text=>{seen.push(text);if(text==="a")await wait;};
  const task=speech.prefetchWindow(["a","b","c"],{});assert.deepEqual(seen,["a"]);speech.stop();release();await task;assert.deepEqual(seen,["a"]);
  await speech.prefetchWindow(["a","b","c"],{});assert.deepEqual(seen,["a","a","b"]);
});
test("default mode uses capability heuristic and preserves explicit preference",()=>{
  assert.equal(recommendedMode({single:true,multi:true,cores:16}),"wasm-mt4");
  assert.equal(recommendedMode({single:true,multi:true,cores:4}),"wasm-mt2");
  assert.equal(recommendedMode({single:true,multi:false,cores:16}),"wasm");
  assert.equal(recommendedMode({single:true,multi:true,cores:16,preferred:"wasm"}),"wasm");
  assert.equal(recommendedMode({single:true,multi:false,cores:16,preferred:"wasm-mt4"}),"wasm");
});
test("continuous acceptance uses four distinct short Chinese paragraphs",()=>{
  assert.equal(CONTINUOUS_CASES.length,4);assert.equal(new Set(CONTINUOUS_CASES).size,4);
  assert.ok(CONTINUOUS_CASES.every(s=>s.length<=80&&/\p{Script=Han}/u.test(s)));
});
test("prefetch replays fragment timing metadata with PCM in the original order",async()=>{
  const r=new PCMRelay(),seen=[];let done;r.promise=new Promise(resolve=>done=resolve);
  const a={sourceLength:5,timings:[{start:0,end:.1,at:0,len:1}]},b={sourceLength:5,timings:[{start:.1,end:.2,at:1,len:1}]};
  r.publish(Float32Array.of(.1),a);const wait=r.join((pcm,info)=>seen.push(info));r.publish(Float32Array.of(.2),b);done();await wait;assert.deepEqual(seen,[a,b]);
});
