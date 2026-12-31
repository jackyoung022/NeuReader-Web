import {readFile,mkdir,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {homedir} from "node:os";
import {existsSync} from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {MODEL_ASSETS,MODEL_REVISION} from "../src/model.js";
import {BACKBONE_FILE,compareBackbone} from "../src/backbone-reference.js";
import {loadIncrementalModel,referenceStream,controlledStream} from "../src/incremental-reference.js";
import {loadFlowModel,flowCPU} from "../src/flow-reference.js";
import {DECODER_FILE,loadDecoder,decoderCPU,pcmStats} from "../src/decoder-reference.js";
import {bindFrontend} from "../src/frontend-bridge.js";
import {validateFrontendFiles} from "./frontend-verify.mjs";
import {PROMPT_TEXT,PROMPT_VOICE} from "../src/prompt-conditioning.js";
import {createSpeechCPU} from "../src/speech-reference.js";
import {generateSpeech} from "../src/speech-generation.js";
import {pcm16,wavBlob} from "../src/wav.js";
const readerMerge=process.argv.includes("--reader-merge");
const root=process.env.NEUTTS_NATIVE_MODEL||(existsSync("model/"+BACKBONE_FILE)?path.resolve("model"):path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache","huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION));
async function load(name){const bytes=await readFile(path.join(root,name)),e=MODEL_ASSETS[name];if(bytes.length!==e.size||createHash("sha256").update(bytes).digest("hex")!==e.sha)throw Error("权重校验失败 "+name);return bytes;}
const bb=await load(BACKBONE_FILE),db=await load(DECODER_FILE),model=loadIncrementalModel(bb),flow=loadFlowModel(bb),decoder=loadDecoder(bb,db);
const control=controlledStream(model).slice(0,4),ref=referenceStream(model,control),incremental=createSpeechCPU(model).append(control);
const projection=compareBackbone(incremental.z,ref.z,.002),logits=compareBackbone(incremental.logits,ref.logits,.002);
const dir=path.resolve("public/neutts-frontend"),manifest=await validateFrontendFiles(dir),{default:createModule}=await import(pathToFileURL(path.join(dir,"frontend.mjs")).href);
const module=await createModule({locateFile:n=>path.join(dir,n),print:()=>{},printErr:()=>{}}),frontend=bindFrontend(module,bb);
let prepared;try{prepared=frontend.prepare(PROMPT_TEXT,"zh",PROMPT_VOICE);}finally{frontend.close();}
console.log("实际权重、独立增量 CPU 与官方前处理通过，开始 CPU 数值语音参考（不是 Chrome GPU）…");
let last="";const g=await generateSpeech(model,prepared,{c:createSpeechCPU(model),v:createSpeechCPU(model),flow:{generate:(z,n)=>flowCPU(flow,z,n)},mergeForced:readerMerge,promptCapacity:readerMerge?700:256,onStatus:msg=>{if(msg!==last){console.log(msg);last=msg;}}});
const {latents,...generation}=g,warmY=prepared.reference.y.slice(-Math.min(72,prepared.reference.frames)*decoder.d),actual=decoderCPU(decoder,latents,{warmY});
const stats=pcmStats(actual.pcm,g.frameCount,decoder),cut=g.unitTiming[0].startSlot*480,pcm=actual.pcm.slice(cut);
let ss=0,peak=0;for(const v of pcm){ss+=v*v;peak=Math.max(peak,Math.abs(v));}
const report={status:"pass",kind:"neutts-zh-cpu-math-reference",modelInference:true,backend:"cpu-reference",modelRevision:MODEL_REVISION,frontendIdentity:manifest.identity,language:"zh",voice:PROMPT_VOICE,text:PROMPT_TEXT,projection,logits,...generation,untrimmedSamples:stats.samples,untrimmedRms:stats.rms,untrimmedPeak:stats.peak,trimSamples:cut,samples:pcm.length,sampleRate:decoder.sr,seconds:pcm.length/decoder.sr,rms:Math.sqrt(ss/pcm.length),peak,subjectiveListening:"not tested",testedAt:new Date().toISOString()};
const out=readerMerge?"build/webgpu/speech-cpu-reader-merge":"build/webgpu/speech-cpu";
await mkdir(out,{recursive:true});
await writeFile(out+"/report.json",JSON.stringify(report,null,2)+"\n");
await writeFile(out+"/neutts-cpu-zh.wav",Buffer.from(await wavBlob([pcm16(pcm)],decoder.sr).arrayBuffer()));
console.log(JSON.stringify(report,null,2));
