// Offline, authorized local weights; reference only, never GPU or speech claim.
import {readFile,mkdir,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import path from "node:path";
import {homedir} from "node:os";
import {MODEL_ASSETS,MODEL_REVISION} from "../src/model.js";
import {BACKBONE_FILE,loadBackbone,backboneCPU,compareBackbone} from "../src/backbone-reference.js";
const local=path.resolve("model"),root=process.env.NEUTTS_NATIVE_MODEL||(existsSync(path.join(local,BACKBONE_FILE))?local:path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache","huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION));
const bytes=await readFile(path.join(root,BACKBONE_FILE)),expected=MODEL_ASSETS[BACKBONE_FILE];
if(bytes.length!==expected.size||createHash("sha256").update(bytes).digest("hex")!==expected.sha)throw Error("主干权重 SHA-256 校验失败");
const model=loadBackbone(bytes),start=performance.now(),result=backboneCPU(model),cpuReferenceMs=performance.now()-start;
const prefix=backboneCPU(model,model.input.slice(0,4*model.d));
const causal=prefix.checkpoints.map((x,i)=>compareBackbone(x,result.checkpoints[i].subarray(0,x.length)));
const zPrefix=compareBackbone(prefix.z,result.z.subarray(0,prefix.z.length));
const stats=a=>{if(!a.every(Number.isFinite))throw Error("CPU 非有限输出");return {size:a.length,rms:Math.sqrt(a.reduce((n,v)=>n+v*v,0)/a.length),peak:Math.max(...a.map(Math.abs))};};
const report={status:"pass",kind:"neutts-backbone-cpu-reference",modelInference:false,modelRevision:MODEL_REVISION,inputKind:"controlled-token-embedding-rows",tokenIds:model.tokenIds,physicalLayers:model.layers,scheduledLayers:model.schedule.length,heads:model.heads,hiddenSize:model.d,ffn:model.ffn,zdim:model.zdim,schedule:model.schedule,loop:model.loop,checkpoints:result.checkpoints.map(stats),projection:stats(result.z),prefixInvariance:{layers:causal,projection:zPrefix},cpuReferenceMs,testedAt:new Date().toISOString()};
await mkdir("build/webgpu",{recursive:true});await writeFile("build/webgpu/backbone-cpu-reference.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));
