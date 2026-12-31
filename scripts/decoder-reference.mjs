// Real authorized weight end-to-end controlled CPU latent and cold-state PCM.
import {readFile,mkdir,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import {homedir} from "node:os";
import path from "node:path";
import {MODEL_ASSETS,MODEL_REVISION} from "../src/model.js";
import {BACKBONE_FILE,compareBackbone} from "../src/backbone-reference.js";
import {loadIncrementalModel,controlledStream,referenceStream,PREFILL_TOKENS} from "../src/incremental-reference.js";
import {loadFlowModel,flowCPU,fixedNoise} from "../src/flow-reference.js";
import {DECODER_FILE,DECODER_FRAMES,loadDecoder,decoderCPU,pcmStats} from "../src/decoder-reference.js";
const local=path.resolve("model"),root=process.env.NEUTTS_NATIVE_MODEL||(Object.keys(MODEL_ASSETS).every(n=>existsSync(path.join(local,n)))?local:path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache","huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION));
async function verified(file){const bytes=await readFile(path.join(root,file)),e=MODEL_ASSETS[file];if(bytes.length!==e.size||createHash("sha256").update(bytes).digest("hex")!==e.sha)throw Error("模型校验失败："+file);return bytes;}
const bb=await verified(BACKBONE_FILE),db=await verified(DECODER_FILE),m=loadDecoder(bb,db),backbone=loadIncrementalModel(bb),flow=loadFlowModel(bb),elements=controlledStream(backbone).slice(0,PREFILL_TOKENS);
let r=referenceStream(backbone,elements);const latents=new Float32Array(DECODER_FRAMES*m.X),start=performance.now();
for(let i=0;i<DECODER_FRAMES;i++){const g=flowCPU(flow,r.z.slice(-flow.Z),fixedNoise(m.X,2026+i));latents.set(g.latent,i*m.X);elements.push({kind:"frame",values:g.latent.slice()});r=referenceStream(backbone,elements);}
const generationMs=performance.now()-start,t=performance.now(),full=decoderCPU(m,latents),decoderMs=performance.now()-t;
const short=decoderCPU(m,latents.slice(0,(DECODER_FRAMES-1)*m.X)),prefix=compareBackbone(full.pcm.subarray(0,short.pcm.length),short.pcm,1e-5);
const report={status:"pass",kind:"neutts-controlled-decoder-cpu-reference",modelInference:false,linguisticSpeech:false,modelRevision:MODEL_REVISION,generatedFrames:DECODER_FRAMES,postCalibration:"affH",decoderLayers:m.layers.length,upsampleRatios:m.ratios,checkpoints:Object.keys(full.checkpoints),...pcmStats(full.pcm,DECODER_FRAMES,m),prefix,generationMs,decoderMs,testedAt:new Date().toISOString()};
await mkdir("build/webgpu",{recursive:true});await writeFile("build/webgpu/decoder-cpu-reference.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));
