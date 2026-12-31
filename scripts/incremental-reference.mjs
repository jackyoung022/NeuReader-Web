// Independent full-prefix F16 K/V CPU reference using the actual authorized model.
// This is not browser execution, official runtime output, or generated speech.
import {readFile,mkdir,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import {homedir} from "node:os";
import path from "node:path";
import {MODEL_ASSETS,MODEL_REVISION} from "../src/model.js";
import {BACKBONE_FILE,compareBackbone} from "../src/backbone-reference.js";
import {loadIncrementalModel,controlledStream,referenceStream,PREFILL_TOKENS,KV_TOLERANCE} from "../src/incremental-reference.js";
const local=path.resolve("model"),root=process.env.NEUTTS_NATIVE_MODEL||(existsSync(path.join(local,BACKBONE_FILE))?local:path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache","huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION));
const bytes=await readFile(path.join(root,BACKBONE_FILE)),expected=MODEL_ASSETS[BACKBONE_FILE];
if(bytes.length!==expected.size||createHash("sha256").update(bytes).digest("hex")!==expected.sha)throw Error("主干权重 SHA-256 校验失败");
const model=loadIncrementalModel(bytes),streams=[controlledStream(model),controlledStream(model,true)];
const stats=a=>{if(!a.every(Number.isFinite)||!a.some(v=>v!==0))throw Error("CPU 输出无效");return {size:a.length,rms:Math.sqrt(a.reduce((n,v)=>n+v*v,0)/a.length),peak:Math.max(...a.map(Math.abs))};};
const reports=[];let start=performance.now();
for(const elements of streams){
  const full=referenceStream(model,elements),prefix=referenceStream(model,elements.slice(0,PREFILL_TOKENS)),verify=(a,b)=>compareBackbone(a,b.subarray(0,a.length),KV_TOLERANCE);
  reports.push({tokens:elements.length,kinds:elements.map(e=>e.kind),layers:full.checkpoints.map(stats),projection:stats(full.z),eventLogits:stats(full.logits),prefixInvariance:{layers:prefix.checkpoints.map((a,i)=>verify(a,full.checkpoints[i])),projection:verify(prefix.z,full.z),eventLogits:verify(prefix.logits,full.logits)}});
}
const report={status:"pass",kind:"neutts-incremental-f16-cpu-reference",modelInference:false,modelRevision:MODEL_REVISION,physicalLayers:model.layers,scheduledLayers:model.schedule.length,cachePrecision:"f16-kv-f32-q",inputKind:"controlled-token-bos-event-and-teacher-forced-frame",events:model.events,latentWidth:model.xdim,streams:reports,cpuReferenceMs:performance.now()-start,testedAt:new Date().toISOString()};
await mkdir("build/webgpu",{recursive:true});await writeFile("build/webgpu/incremental-cpu-reference.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));
