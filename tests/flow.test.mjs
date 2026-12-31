import test from "node:test";
import assert from "node:assert/strict";
import {fixedNoise,flowCPU,compareFlow} from "../src/flow-reference.js";
import {flowShaders} from "../src/webgpu-flow.js";
test("controlled acoustic noise is deterministic, finite and seed-dependent",()=>{
  assert.deepEqual(fixedNoise(96,2026),fixedNoise(96,2026));assert.notDeepEqual(fixedNoise(96,2026),fixedNoise(96,2027));
  assert.ok(fixedNoise(96,2026).every(Number.isFinite));
});
test("flow reference four Euler steps use the actual step count and update latent",()=>{
  const linear=(cols,rows,b)=>({cols,rows,w:new Float32Array(cols*rows),b:Float32Array.from(b??Array(rows).fill(0))});
  const model={W:2,X:2,Z:2,S:4,time:Array.from({length:4},()=>new Float32Array(2)),blocks:[],cond:linear(2,2),inp:linear(2,2),fada:linear(2,4),out:linear(2,2,[2,-4])};
  const r=flowCPU(model,Float32Array.of(0,0),Float32Array.of(1,2));
  assert.equal(r.frames.length,4);assert.deepEqual([...r.frames[0]],[1.5,1]);assert.deepEqual([...r.latent],[3,-2]);assert.equal(compareFlow(r,r).latent.relativeL2,0);
  assert.throws(()=>flowCPU(model,Float32Array.of(NaN,0),Float32Array.of(1,2)),/无效/);
});
test("flow shaders implement scale and shift, residual gate, and Euler step",()=>{
  const s=flowShaders(512,4);assert.match(s.mod,/1\.0\+a\[512u\+i\]/);assert.match(s.gated,/a\[1024u\+i\]/);assert.match(s.euler,/v\[i\]\/f32\(4\)/);
});
