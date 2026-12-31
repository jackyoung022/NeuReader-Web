// Local real weight CPU controlled acoustic feedback reference. Not audio.
import {readFile,mkdir,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import {homedir} from "node:os";
import path from "node:path";
import {MODEL_ASSETS,MODEL_REVISION} from "../src/model.js";
import {BACKBONE_FILE} from "../src/backbone-reference.js";
import {loadIncrementalModel,controlledStream,referenceStream,PREFILL_TOKENS} from "../src/incremental-reference.js";
import {loadFlowModel,flowCPU,fixedNoise} from "../src/flow-reference.js";
const local=path.resolve("model"),root=process.env.NEUTTS_NATIVE_MODEL||(existsSync(path.join(local,BACKBONE_FILE))?local:path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache","huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION));
const bytes=await readFile(path.join(root,BACKBONE_FILE)),expected=MODEL_ASSETS[BACKBONE_FILE];
if(bytes.length!==expected.size||createHash("sha256").update(bytes).digest("hex")!==expected.sha)throw Error("主干权重 SHA-256 校验失败");
const backbone=loadIncrementalModel(bytes),model=loadFlowModel(bytes),elements=controlledStream(backbone).slice(0,PREFILL_TOKENS),stats=a=>{if(!a.every(Number.isFinite))throw Error("CPU 参考输出非有限值");return {size:a.length,rms:Math.sqrt(a.reduce((n,v)=>n+v*v,0)/a.length),peak:Math.max(...a.map(Math.abs))};};
let reference=referenceStream(backbone,elements),generated=[];const start=performance.now();
for(let i=0;i<3;i++){
  const z=reference.z.slice(-model.Z),t=performance.now(),output=flowCPU(model,z,fixedNoise(model.X,2026+i)),flowMs=performance.now()-t;
  elements.push({kind:"frame",values:output.latent.slice()});reference=referenceStream(backbone,elements);
  generated.push({position:elements.length-1,flowMs,latent:stats(output.latent),velocities:output.velocities.map(stats),nextZ:stats(reference.z.slice(-model.Z)),nextEventLogits:stats(reference.logits.slice(-backbone.events))});
}
const report={status:"pass",kind:"neutts-flow-cpu-reference",modelInference:false,modelRevision:MODEL_REVISION,flowSteps:model.S,headDepth:model.depth,prefillTokens:PREFILL_TOKENS,latentWidth:model.X,generatedFrames:generated.length,generated,elapsedMs:performance.now()-start,testedAt:new Date().toISOString()};
await mkdir("build/webgpu",{recursive:true});await writeFile("build/webgpu/flow-cpu-reference.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));
