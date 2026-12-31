// Sequential real Chrome runs, never concurrently competing for device CPU.
import {spawnSync} from "node:child_process";
import {readFile,mkdir,writeFile} from "node:fs/promises";
import path from "node:path";
import {CHINESE_CASES} from "../src/benchmark.js";
const quality=process.argv.includes("--quality"),reps=quality?1:Number(process.env.NEUTTS_PERF_REPS||2);
if(!Number.isInteger(reps)||reps<1||reps>5)throw Error("NEUTTS_PERF_REPS must be 1–5");
const devices=process.argv.includes("--gpu")?["wasm-mt4","webgpu"]:quality?[process.env.NEUTTS_SMOKE_DEVICE||"wasm"]:["wasm","wasm-mt2","wasm-mt4"];
const cases=quality?CHINESE_CASES.map(c=>c.id):["baseline"];
const runId=new Date().toISOString().replace(/[:.]/g,"-");
const results=[];
for(let rep=1;rep<=reps;rep++)for(const device of devices)for(const id of cases){
  const run=runId+"-"+rep;
  console.log(`\n== ${device} / ${id} / ${rep} of ${reps} ==`);
  const result=spawnSync(process.execPath,["scripts/chrome-smoke.mjs"],{stdio:"inherit",env:{...process.env,NEUTTS_SMOKE_WEBGPU:"0",NEUTTS_SMOKE_BACKBONE:"0",NEUTTS_SMOKE_INCREMENTAL:"0",NEUTTS_SMOKE_FLOW:"0",NEUTTS_SMOKE_DECODER:"0",NEUTTS_SMOKE_PROMPT:"0",NEUTTS_SMOKE_SPEECH:"0",NEUTTS_SMOKE_READER:"0",NEUTTS_SMOKE_STREAM:"0",NEUTTS_SMOKE_DEVICE:device,NEUTTS_SMOKE_CASE:id,NEUTTS_SMOKE_RUN:run}});
  const file=path.join("build/chrome-perf",device,id,run,"report.json");
  try{results.push({...JSON.parse(await readFile(file,"utf8")),run,file});}catch{results.push({status:"failed",device,caseId:id,run,error:`Chrome process exited ${result.status??result.error?.code}`});}
}
const median=values=>{const a=values.slice().sort((a,b)=>a-b);return a.length?a.length%2?a[(a.length-1)/2]:(a[a.length/2-1]+a[a.length/2])/2:null;};
const summary=devices.map(device=>{const valid=results.filter(r=>r.device===device&&r.status==="pass");return {device,passed:valid.length,attempted:results.filter(r=>r.device===device).length,medianRTF:quality?null:median(valid.map(r=>r.rtf)),medianFirstMs:quality?null:median(valid.map(r=>r.firstMs))};});
const report={runId,quality,summary,results};
await mkdir("build/chrome-perf",{recursive:true});await writeFile(path.join("build/chrome-perf",(quality?"quality-":"compare-")+runId+".json"),JSON.stringify(report,null,2)+"\n");
console.table(summary);if(results.some(r=>r.status!=="pass"))process.exitCode=1;
