import test from "node:test";
import assert from "node:assert/strict";
import {floatToHalf,roundHalf} from "../src/half.js";
import {halfToFloat} from "../src/gguf-inspect.js";
import {causalAttention,compareBackbone} from "../src/backbone-reference.js";
import {encodeElements,inputEmbeddings,eventLogits,validateElement,compareChunk} from "../src/incremental-reference.js";
import {incrementalShaders} from "../src/webgpu-incremental.js";

test("IEEE binary16 conversion handles ties-to-even, subnormals, overflow and signed zero",()=>{
  assert.equal(floatToHalf(1),0x3c00);assert.equal(floatToHalf(-2),0xc000);assert.equal(floatToHalf(1+2**-11),0x3c00);
  assert.equal(floatToHalf(1+3*2**-11),0x3c02);assert.equal(floatToHalf(2**-24),1);assert.equal(floatToHalf(2**-25),0);
  assert.equal(floatToHalf(3*2**-25),2);assert.equal(floatToHalf(65504),0x7bff);assert.equal(floatToHalf(65520),0x7c00);
  assert.equal(floatToHalf(-0),0x8000);assert.ok(Object.is(roundHalf(-0),-0));assert.ok(Number.isNaN(roundHalf(NaN)));
  // Every finite F16 bit pattern can be represented losslessly as F32.
  for(let i=0;i<65536;i++){if(((i>>10)&31)!==31)assert.equal(floatToHalf(halfToFloat(i)),i);}
});
test("F16 attention uses rounded values and cannot see future positions",()=>{
  const qkv=Float32Array.of(0,0,0,0,1.0001,2.0002,0,0,0,0,3.0002,4.0003,0,0,0,0,90,120);
  const half=causalAttention(qkv,2,1,{halfKV:true}),prefix=causalAttention(qkv.subarray(0,12),2,1,{halfKV:true});
  assert.deepEqual([...half.slice(0,4)],[1,2,2,3]);assert.deepEqual([...prefix],[1,2,2,3]);assert.notDeepEqual([...causalAttention(qkv,2,1).slice(0,4)],[1,2,2,3]);
});
test("actual-style inputs use token/event rows, zero-row BOS addition, and half-rounded frame projection",()=>{
  const model={d:2,xdim:2,zdim:2,events:2,eventBase:3,table:5,embeddings:Float32Array.of(1,2,3,4,5,6,7,8,9,10),bos:Float32Array.of(10,20),inp:Float32Array.of(1,2,3,4),eventW:Float32Array.of(1,2,3,4),eventB:Float32Array.of(5,6)};
  const elements=[{kind:"token",id:1},{kind:"bos"},{kind:"event",id:1},{kind:"frame",values:Float32Array.of(1.0001,2.0001)}];
  const enc=encodeElements(model,elements);assert.deepEqual([...enc.ids],[1,0,4,0]);assert.deepEqual([...enc.kinds],[0,1,0,2]);assert.deepEqual([...enc.frames.slice(-2)],[1,2]);
  assert.deepEqual([...inputEmbeddings(model,elements)],[3,4,11,22,9,10,6,13]);
  assert.deepEqual([...eventLogits(model,Float32Array.of(1,2,3,4))],[10,17,16,31]);
  assert.throws(()=>validateElement(model,{kind:"event",id:2}),/范围/);
  assert.throws(()=>validateElement(model,{kind:"token",id:3}),/范围/);
  assert.throws(()=>validateElement(model,{kind:"frame",values:Float32Array.of(NaN,1)}),/声学帧/);
});
test("incremental shader uses absolute position, packed F16 cache, causal bounds, and bounded capacity",()=>{
  const s=incrementalShaders(512,8,96,111,4,64);assert.match(s.storeKV,/base\[0\]\+t/);assert.match(s.storeKV,/pos>=64u/);
  assert.match(s.storeKV,/pack2x16float/);assert.match(s.storeKV,/slot=pos\*256u/);assert.match(s.attention,/k<=last/);
  assert.match(s.attention,/unpack2x16float/);assert.match(s.input,/kinds\[t\]==2u/);assert.match(s.eventBias,/i%111u/);
});
test("chunk diagnostics compare only selected absolute positions and reject a wrong event output",()=>{
  const model={d:2,zdim:1,events:2,schedule:[{block:0,pass:-1}]},ref={x:Float32Array.of(1,2,3,4),checkpoints:[Float32Array.of(5,6,7,8)],z:Float32Array.of(9,10),logits:Float32Array.of(11,12,13,14)};
  const chunk={x:Float32Array.of(3,4),layers:[Float32Array.of(7,8)],z:Float32Array.of(10),logits:Float32Array.of(13,14)};
  const checked=compareChunk(model,chunk,ref,1,1);assert.equal(checked.eventLogits.relativeL2,0);assert.equal(checked.layers.length,1);
  assert.throws(()=>compareChunk(model,{...chunk,logits:Float32Array.of(13,100)},ref,1,1),/一致性/);
});
