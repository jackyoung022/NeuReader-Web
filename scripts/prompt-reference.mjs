// Local Node executes the compiled *official WASM frontend*, then independent
// JS mathematical full-prefix rows, not native/optimized WASM speech output.
import {readFile,mkdir,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {homedir} from "node:os";
import {existsSync} from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {MODEL_ASSETS,MODEL_REVISION} from "../src/model.js";
import {BACKBONE_FILE} from "../src/backbone-reference.js";
import {loadIncrementalModel,referenceStream} from "../src/incremental-reference.js";
import {bindFrontend} from "../src/frontend-bridge.js";
import {validateFrontendFiles} from "./frontend-verify.mjs";
import {PROMPT_TEXT,PROMPT_VOICE,buildPromptBranches,guidanceStats,summarizePrepared} from "../src/prompt-conditioning.js";
const root=process.env.NEUTTS_NATIVE_MODEL||(existsSync("model/"+BACKBONE_FILE)?path.resolve("model"):path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache","huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION));
const bytes=await readFile(path.join(root,BACKBONE_FILE)),e=MODEL_ASSETS[BACKBONE_FILE];
if(bytes.length!==e.size||createHash("sha256").update(bytes).digest("hex")!==e.sha)throw Error("主干权重校验失败");
const dir=path.resolve("public/neutts-frontend"),manifest=await validateFrontendFiles(dir);
const {default:createModule}=await import(pathToFileURL(path.join(dir,"frontend.mjs")).href);
let t=performance.now();const module=await createModule({locateFile:n=>path.join(dir,n),print:()=>{},printErr:()=>{}}),frontend=bindFrontend(module,bytes);
const model=loadIncrementalModel(bytes);let prepared,auxiliary;
try{
  prepared=frontend.prepare(PROMPT_TEXT,"zh",PROMPT_VOICE);const alt=frontend.prepare(PROMPT_TEXT,"zh","wei"),changed=frontend.prepare("2026年12月30日。","zh","hao");
  if(prepared.prompt.normalized!==alt.prompt.normalized||prepared.reference.x[0]===alt.reference.x[0]||changed.prompt.normalized===prepared.prompt.normalized)throw Error("切换文本/音色失败");
  auxiliary=[summarizePrepared(alt,buildPromptBranches(model,alt)),summarizePrepared(changed,buildPromptBranches(model,changed))];
}finally{frontend.close();}
const frontendMs=performance.now()-t,branches=buildPromptBranches(model,prepared),info=summarizePrepared(prepared,branches);
console.log("官方前处理通过，开始独立 CPU 参考：",info.conditionedTokens,"tokens");
t=performance.now();const ref=referenceStream(model,branches.conditioned),cpuReferenceMs=performance.now()-t;
const at=i=>({z:ref.z.subarray((i-1)*model.zdim,i*model.zdim),logits:ref.logits.subarray((i-1)*model.events,i*model.events)});
const guided=guidanceStats(model,at(info.conditionedTokens),at(info.voiceLessTokens),branches.settings);
const gapSum=guided.gap.reduce((s,v)=>s+v,0),referenceGapPeakSlot=guided.gap.reduce((best,p,i)=>p>guided.gap[best]?i:best,0);
if(Math.abs(gapSum-1)>1e-5)throw Error("参考间隔概率校验失败");
const report={status:"pass",kind:"neutts-official-frontend-cpu-reference",modelInference:false,linguisticSpeech:false,modelRevision:MODEL_REVISION,frontendIdentity:manifest.identity,...info,auxiliary,frontendMs,cpuReferenceMs,referenceGapClasses:guided.gap.length,referenceGapPeakSlot,referenceGapSampled:false,gapSum,testedAt:new Date().toISOString()};
await mkdir("build/webgpu",{recursive:true});await writeFile("build/webgpu/prompt-cpu-reference.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));
