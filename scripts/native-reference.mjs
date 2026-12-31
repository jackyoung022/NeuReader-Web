// Optional reference ONLY, never used by the browser. Requires an already
// installed authorized NeuReader native worker and Mini 1 model directory.
import {spawn} from "node:child_process";
import {createInterface} from "node:readline";
import {performance} from "node:perf_hooks";
import {readFile,stat} from "node:fs/promises";
import path from "node:path";
import {createHash} from "node:crypto";
import {BENCHMARK_CASES} from "../src/benchmark.js";
import {alignTimings} from "../src/timing.js";
import {MODEL_ASSETS,RUNTIME_VERSION} from "../src/model.js";
const runtime=process.env.NEUTTS_NATIVE_RUNTIME,models=process.env.NEUTTS_NATIVE_MODEL;
if(!runtime||!models)throw Error("Set NEUTTS_NATIVE_RUNTIME and NEUTTS_NATIVE_MODEL to existing authorized local directories.");
for(const [name,asset] of Object.entries(MODEL_ASSETS)){
  const file=path.join(models,name);
  if((await stat(file)).size!==asset.size||createHash("sha256").update(await readFile(file)).digest("hex")!==asset.sha)throw Error("Model snapshot checksum mismatch: "+name);
}
const start=performance.now(),child=spawn(path.join(runtime,"neutts-engine"),[models,runtime,"cpu"],{stdio:["pipe","pipe","ignore"],env:{...process.env,NEUTTS_TELEMETRY:"0"}});
const lines=createInterface({input:child.stdout});
let caseIndex=0,initMs,requestStarted,firstMs,words=[],results=[];
const timeout=setTimeout(()=>{child.kill();console.error("Native reference timeout");process.exitCode=1;},180000);
function fail(message){console.error(message);process.exitCode=1;clearTimeout(timeout);child.kill();}
function next(){
  if(caseIndex===BENCHMARK_CASES.length){console.log(JSON.stringify({backend:"native-cpu (NOT WASM/WebGPU)",runtime:RUNTIME_VERSION,initMs,results},null,2));child.stdin.end(JSON.stringify({type:"shutdown"})+"\n");clearTimeout(timeout);return;}
  const {text,language,voice}=BENCHMARK_CASES[caseIndex];words=[];firstMs=null;requestStarted=performance.now();
  child.stdin.write(JSON.stringify({type:"synthesize",id:caseIndex+1,text,language,speaker:voice})+"\n");
}
lines.on("line",line=>{
  let m;try{m=JSON.parse(line);}catch{return fail("Unexpected native protocol");}
  if(m.type==="ready"){if(m.version!==RUNTIME_VERSION)return fail("Runtime version mismatch");initMs=performance.now()-start;next();}
  else if(m.type==="audio"&&firstMs===null){firstMs=performance.now()-requestStarted;}
  else if(m.type==="word"){words.push({text:m.text,start:m.start,end:m.end});}
  else if(m.type==="done"){
    const totalMs=performance.now()-requestStarted,item=BENCHMARK_CASES[caseIndex];
    results.push({language:item.language,voice:item.voice,firstMs,totalMs,seconds:m.seconds,rtf:totalMs/1000/m.seconds,alignedRanges:alignTimings(item.text,words,m.seconds).length});
    caseIndex++;next();
  }else if(m.type==="error"||m.type==="fatal")fail(m.error||"Native error");
});
child.on("error",error=>fail(error.message));
child.on("exit",code=>{clearTimeout(timeout);if(caseIndex!==BENCHMARK_CASES.length||code!==0)process.exitCode=1;});
