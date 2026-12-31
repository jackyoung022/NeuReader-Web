import test from "node:test";
import assert from "node:assert/strict";
import {TimedGrammar,FRAME,EOS,START,END,DUR,planReferenceGap,sampleEvent,seededUniform} from "../src/speech-generation.js";
import {PAUSE_FRAME} from "../src/neutts-pause.js";
import {decoderLayout} from "../src/decoder-reference.js";
import {causalAttention} from "../src/backbone-reference.js";
import {backboneShaders} from "../src/webgpu-backbone.js";
import {decoderShaders} from "../src/webgpu-decoder.js";
test("official gap retains original reference frames and pre-appends only eligible pauses",()=>{
  const b={referenceFrames:44,endSlot:1},r={frames:45};
  assert.deepEqual(planReferenceGap(b,r,0,64),{gap:0,kept:44,until:1,pause:0});
  assert.deepEqual(planReferenceGap(b,r,21,64),{gap:21,kept:45,until:18,pause:3});
  assert.throws(()=>planReferenceGap(b,r,101,64),/间隔/);
  assert.equal(PAUSE_FRAME.length,96);assert.ok(PAUSE_FRAME.every(Number.isFinite));
});
test("timed grammar forces START/END, honors first duration floor and EOS boundary",()=>{
  const g=new TimedGrammar(2,5,8);
  g.advance(FRAME,0);assert.equal(g.choices(1).forced,START+1);
  g.advance(START+1,1);assert.ok(!g.choices(1).allowed.includes(DUR+7));assert.throws(()=>g.advance(DUR+7,1));
  g.advance(DUR+8,1);g.advance(FRAME,1);g.advance(FRAME,2);
  assert.equal(g.choices(3).forced,END+1);g.advance(END+1,3);
  g.advance(START+1,3);g.advance(DUR+3,3);g.advance(FRAME,3);
  assert.equal(g.choices(4).forced,END);g.advance(END,4);
  assert.ok(g.choices(4).allowed.includes(EOS));assert.ok(!g.choices(4).allowed.includes(DUR+1));
  g.advance(EOS,4);assert.deepEqual(g.timing,[{startSlot:5,endSlot:13},{startSlot:13,endSlot:16}]);
});
test("timed grammar rejects premature EOS and requires trailing gap at a whole frame",()=>{
  const g=new TimedGrammar(1,0,1);assert.throws(()=>g.advance(EOS,0));
  g.advance(START,0);g.advance(DUR+1,0);g.advance(END+1,0);
  assert.ok(!g.choices(0).allowed.includes(EOS));g.advance(DUR+3,0);g.advance(FRAME,0);assert.equal(g.choices(1).forced,EOS);
});
test("seeded event draws are reproducible and masked",()=>{
  const a=seededUniform(2026),b=seededUniform(2026),logits=new Float32Array(111);
  logits[0]=1e5;
  for(let i=0;i<20;i++)assert.equal(sampleEvent(logits,[10,20],1,a),sampleEvent(logits,[10,20],1,b));
  assert.equal(sampleEvent(logits,[45],1,a),45);
  assert.throws(()=>sampleEvent(logits,[],1,a));assert.throws(()=>sampleEvent(logits,[111],1,a));
});
test("decoder window drops old values, and warm-up uses bounded causal tail",()=>{
  const qkv=Float32Array.of(0,0,0,0,2,2,0,0,0,0,4,4,0,0,0,0,8,8);
  assert.deepEqual([...causalAttention(qkv,2,1,{window:2})],[2,2,3,3,6,6]);
  assert.match(backboneShaders(512,8,110,96).attention,/let first=max\(t\+1u,96u\)-96u/);
  const m={X:96,d:512,window:96,spf:1920,conv0:{k:3,dil:1},stages:[8,6,5,4].map(r=>({r,res:[1,3,9].map(dil=>({c1:{k:3,dil}}))})),out:{k:7,dil:1}};
  assert.deepEqual(decoderLayout(m,new Float32Array(40*96),new Float32Array(45*512)),{generated:40,warm:45,tail:10});
  assert.throws(()=>decoderLayout(m,new Float32Array(65*96),new Float32Array(45*512)));
  assert.match(decoderShaders(512).snake(32),/gid.x\+gid.y\*ng.x\*64u/);
});
