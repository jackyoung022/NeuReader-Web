// Protocol/state tests only. This mock never enters the application or build and
// does not claim to be a model, an audio quality test or a browser benchmark.
import test from "node:test";
import assert from "node:assert/strict";
import {NeuralSpeech} from "../src/engines.js";
test("concurrent initialization is coalesced and warm initialization reuses it",async()=>{
  const WorkerBefore=globalThis.Worker;let sent=0;
  class MockWorker{
    postMessage(request){sent++;queueMicrotask(()=>this.onmessage?.({data:{type:"result",id:request.id,data:{backend:"wasm",identity:"test",initMs:42}}}));}
    terminate(){}
  }
  globalThis.Worker=MockWorker;
  try{
    const speech=new NeuralSpeech();const [a,b]=await Promise.all([speech.initialize(),speech.initialize()]);
    assert.equal(sent,1);assert.equal(a.initMs,42);assert.equal(b.initMs,42);
    assert.equal((await speech.initialize()).initMs,0);assert.equal(sent,1);
    speech.disposeWorker();
  }finally{globalThis.Worker=WorkerBefore;}
});
test("stopping pending initialization terminates worker and rejects all waiters",async()=>{
  const WorkerBefore=globalThis.Worker;let terminated=0;
  class MockWorker{postMessage(){}terminate(){terminated++;}}
  globalThis.Worker=MockWorker;
  try{
    const speech=new NeuralSpeech(),request=speech.initialize();
    speech.stop();await assert.rejects(request,{name:"AbortError"});
    assert.equal(terminated,1);assert.equal(speech.pending.size,0);assert.equal(speech.worker,null);
  }finally{globalThis.Worker=WorkerBefore;}
});
test("uncached benchmark passes original text and language to worker",async()=>{
  const WorkerBefore=globalThis.Worker,requests=[];
  class MockWorker{
    postMessage(request){
      requests.push(request);
      queueMicrotask(()=>this.onmessage({data:{type:"result",id:request.id,data:request.type==="init"?{backend:"wasm",identity:"test",initMs:42}:{pcm:new Float32Array([0,.5]),sampleRate:24000,metrics:{firstMs:1,totalMs:2,seconds:1,rtf:.002,language:request.language},timings:[]}}}));
    }
    terminate(){}
  }
  globalThis.Worker=MockWorker;
  try{
    const speech=new NeuralSpeech(),result=await speech.benchmark();
    assert.equal(result.results.length,3);assert.equal(requests.length,4);
    assert.deepEqual(requests.slice(1).map(x=>x.language),["zh","zh","en"]);
    assert.ok(requests.slice(1).every(x=>typeof x.text==="string"&&x.text.length>15));
    speech.disposeWorker();
  }finally{globalThis.Worker=WorkerBefore;}
});
