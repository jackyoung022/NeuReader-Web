import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {boundedCheck,checkDeviceCapabilities,audioOutputLabel} from "../src/device-diagnostics.js";
const never=()=>new Promise(()=>{});
test("audio route labels are synchronous and independent of model, network, or GPU",()=>{
  assert.equal(audioOutputLabel("ios"),"原生媒体播放");assert.equal(audioOutputLabel("android"),"Web Audio · 移动缓冲");assert.equal(audioOutputLabel("desktop"),"Web Audio");
});
test("hung adapter does not block successful CPU probe and is bounded",async()=>{
  const order=[];let calls=0;
  const [cpu,gpu]=await checkDeviceCapabilities({nav:{gpu:{requestAdapter(){calls++;return never();}}},isolated:true,readManifest:async()=>({}),timeoutMs:30,onCPU:()=>order.push("cpu"),onAdapter:r=>{assert.equal(r.state,"timeout");order.push("adapter");},onGPU:()=>order.push("gpu")});
  assert.equal(cpu.single.state,"ok");assert.equal(cpu.multi.state,"ok");assert.equal(gpu.available,false);assert.equal(calls,1);assert.deepEqual(order,["cpu","adapter","gpu"]);
});
test("hung and rejected manifests settle, GPU probe remains independent",async()=>{
  const cpuEvents=[],gpuEvents=[];
  const [cpu,gpu]=await checkDeviceCapabilities({nav:{gpu:{requestAdapter:async()=>({info:{isFallbackAdapter:false}})}},isolated:true,readManifest:device=>device==="wasm"?never():device==="wasm-mt4"?Promise.reject(Error("network")):Promise.resolve({}),timeoutMs:30,onCPU:x=>cpuEvents.push(x),onGPU:x=>gpuEvents.push(x)});
  assert.equal(cpu.single.state,"timeout");assert.equal(cpu.multi.state,"error");assert.equal(gpu.available,true);assert.equal(cpuEvents.length,1);assert.equal(gpuEvents.length,1);
});
test("adapter unavailable on iOS without GPU and single-thread WASM still completes",async()=>{
  const [cpu,gpu]=await checkDeviceCapabilities({nav:{},readManifest:async device=>{assert.equal(device,"wasm");return {};},timeoutMs:30});
  assert.equal(cpu.single.state,"ok");assert.equal(cpu.multi.state,"unsupported");assert.equal(gpu.adapter.state,"unsupported");assert.equal(gpu.available,false);
});
test("bounded storage probe times out, aborts, and ignores late settlement",async()=>{
  let aborted=false,finish;const result=await boundedCheck(signal=>{signal.addEventListener("abort",()=>aborted=true);return new Promise(r=>finish=r);},10);
  assert.deepEqual(result,{state:"timeout"});assert.equal(aborted,true);finish("late");assert.deepEqual(result,{state:"timeout"});
});
test("page renders audio route before capability checks and update does not erase model data",()=>{
  const app=readFileSync(new URL("../src/app.js",import.meta.url),"utf8"),update=readFileSync(new URL("../update.html",import.meta.url),"utf8"),build=readFileSync(new URL("../scripts/build.mjs",import.meta.url),"utf8");
  assert.ok(app.indexOf('$("audio-output-status").textContent=audioOutputLabel(platform)')<app.indexOf('new NeuralSpeech('));
  assert.match(app,/void refreshCapabilities\(\);void refreshModel\(\);/);
  assert.match(update,/ACTIVATE_UPDATE/);assert.doesNotMatch(update,/indexedDB\.deleteDatabase|localStorage\.clear/);assert.match(build,/event\.data\?\.type==="ACTIVATE_UPDATE"/);
});
