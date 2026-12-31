import test from "node:test";
import assert from "node:assert/strict";
import {buildSchedule,layerNorm,causalAttention,projectF32,projectQ8,gelu,backboneCPU,compareBackbone} from "../src/backbone-reference.js";
import {backboneShaders} from "../src/webgpu-backbone.js";
import {extractF32Tensor,inspectGGUF} from "../src/gguf-inspect.js";
test("Mini 1 range loop schedules all 12 applications, rejecting malformed schedules",()=>{
  const s=buildSchedule(9,{a:3,b:6,n:2,use:1,mode:"range"});assert.deepEqual(s.map(x=>x.block),[0,1,2,3,4,5,3,4,5,6,7,8]);assert.deepEqual(s.map(x=>x.pass),[-1,-1,-1,-1,-1,-1,0,0,0,-1,-1,-1]);
  assert.deepEqual(buildSchedule(3,{a:1,b:3,n:2,use:1,mode:"each"}),[{block:0,pass:-1},{block:1,pass:-1},{block:1,pass:0},{block:2,pass:-1},{block:2,pass:2}]);
  assert.throws(()=>buildSchedule(2,{a:0,b:3,n:1,use:1,mode:"range"}),/非法/);
});
test("layer norm, linear projection and GELU reference",()=>{
  const norm=layerNorm(Float32Array.of(1,3,5,5),Float32Array.of(1,1),Float32Array.of(0,0),2);
  assert.ok(Math.abs(norm[0]+1)<1e-5&&Math.abs(norm[1]-1)<1e-5);assert.deepEqual([...norm.slice(2)],[0,0]);
  assert.deepEqual([...projectF32(Float32Array.of(1,2,3,4),Float32Array.of(5,6,7,8),2,2)],[17,39,23,53]);
  assert.equal(gelu(0),0);assert.ok(Math.abs(gelu(1)-.84119)<.00002);assert.ok(gelu(-1)<0);
  const m={rows:1,cols:32,block:32,packed:new Uint32Array(8).fill(0x01010101),scales:Float32Array.of(.5)};
  assert.deepEqual([...projectQ8(m,new Float32Array(64).fill(1))],[16,16]);
});
test("causal attention never sees future positions and uses per-token V",()=>{
  // d=2,H=1, zero Q/K => uniform attention over causal prefix.
  const qkv=Float32Array.of(0,0,0,0,2,4, 0,0,0,0,6,8, 0,0,0,0,100,200);
  const full=causalAttention(qkv,2,1),prefix=causalAttention(qkv.slice(0,12),2,1);
  assert.deepEqual([...full.slice(0,4)],[2,4,4,6]);assert.deepEqual([...prefix],[2,4,4,6]);assert.ok(full[4]>30);
});
test("backbone check rejects mismatched or invalid GPU results",()=>{
  assert.equal(compareBackbone(Float32Array.of(1,2),Float32Array.of(1,2)).relativeL2,0);
  assert.throws(()=>compareBackbone(Float32Array.of(1,3),Float32Array.of(1,2)),/一致性/);
  assert.throws(()=>compareBackbone(Float32Array.of(NaN),Float32Array.of(1)),/非有限/);
  assert.throws(()=>compareBackbone(Float32Array.of(1),Float32Array.of(1,2)),/维度/);
});
test("WGSL sources encode real batched dimensions and causal bounds",()=>{
  const code=backboneShaders(512,8,8);
  assert.match(code.q8(512,1536),/g\.y\*512u/);assert.match(code.q8(512,1536),/g\.y\*1536u/);
  assert.match(code.rope,/src\+32u/);assert.match(code.attention,/k<=t/);assert.match(code.attention,/array<f32,8>/);
  assert.match(code.norm,/0\.00001/);assert.match(code.f32(512,128),/g\.y\*128u/);
});
test("F32 decoder is bounded, little-endian and rejects nonfinite floats",()=>{
  const raw=Buffer.alloc(8);raw.writeFloatLE(1.5,0);raw.writeFloatLE(-2,4);
  const t={name:"vec",dimensions:[2],type:0,byteOffset:0};assert.deepEqual([...extractF32Tensor(raw,t)],[1.5,-2]);
  assert.throws(()=>extractF32Tensor(raw,{...t,dimensions:[3]}),/无效/);
  raw.writeFloatLE(NaN,4);assert.throws(()=>extractF32Tensor(raw,t),/非有限/);
});
