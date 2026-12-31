import test from "node:test";
import assert from "node:assert/strict";
import {validateChinesePCM} from "../src/smoke-validation.js";
import {validateRuntimeFiles} from "../scripts/runtime-verify.mjs";
import {readFile,mkdtemp,rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import path from "node:path";
// Synthetic fixtures below are validator unit tests only and never delivered
// as model audio or reported as browser inference.
function fixture(){
  return {cacheHit:false,pcm:Float32Array.from({length:24000},(_,i)=>i%2===0?.1:-.1),sampleRate:24000,timings:[],metrics:{backend:"wasm",language:"zh",firstMs:10,totalMs:100,seconds:1,rtf:.1,rawWordCount:3}};
}
test("acceptance validator requires current WASM Chinese PCM and real metrics",()=>{
  const data=fixture();assert.equal(validateChinesePCM(data).samples,24000);
  for(const change of [
    d=>{d.cacheHit=true;},d=>{d.metrics.backend="native";},d=>{d.metrics.language="en";},
    d=>{d.pcm.fill(0);},d=>{d.pcm[5]=NaN;},d=>{d.metrics.firstMs=200;},
    d=>{d.metrics.seconds=2;},d=>{d.sampleRate=16000;}
  ]){
    const sample=fixture();change(sample);assert.throws(()=>validateChinesePCM(sample));
  }
});
test("missing compiled runtime cannot pass the Chrome preflight",async()=>{
  const dir=await mkdtemp(path.join(tmpdir(),"neutts-missing-runtime-"));
  try{await assert.rejects(validateRuntimeFiles(dir),/缺少实际编译/);}finally{await rm(dir,{recursive:true,force:true});}
});
test("standalone acceptance page, controls and the production worker agree",async()=>{
  const html=await readFile(new URL("../chrome-smoke.html",import.meta.url),"utf8");
  const source=await readFile(new URL("../src/chrome-smoke.js",import.meta.url),"utf8");
  const worker=await readFile(new URL("../src/ai-worker.js",import.meta.url),"utf8");
  const ids=new Set([...html.matchAll(/id="([^"]+)"/g)].map(m=>m[1]));
  for(const match of source.matchAll(/\$\("([^"]+)"\)/g))assert.ok(ids.has(match[1]),"Missing "+match[1]);
  assert.match(source,/speech\.synthesize\(text,\{language:"zh",voice,device\},false,stream\?/);
  assert.match(worker,/nr_synth/);
  assert.doesNotMatch(source+worker,/speechSynthesis|LocalSpeech|kokoro/i);
});
