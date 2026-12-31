import {readModel,MODEL_REVISION} from "./model.js";
import {BACKBONE_FILE} from "./backbone-reference.js";
import {loadIncrementalModel,referenceStream,compareChunk} from "./incremental-reference.js";
import {adapterContext} from "./webgpu-probe.js";
import {loadBrowserFrontend} from "./frontend-bridge.js";
import {createIncrementalGPU} from "./webgpu-incremental.js";
import {PROMPT_TEXT,PROMPT_VOICE,PROMPT_CAPACITY,buildPromptBranches,guidanceStats,compareGuidance,summarizePrepared} from "./prompt-conditioning.js";
export async function probePrompt(onStatus=()=>{},signal){
  signal?.throwIfAborted();onStatus("载入 SHA-256 验证的 NeuTTS 主干权重及官方前处理…");
  const bytes=await readModel(BACKBONE_FILE),model=loadIncrementalModel(bytes);let frontend,prepared,frontendIdentity,auxiliary,frontendMs;
  try{
    const t=performance.now();frontend=await loadBrowserFrontend(bytes,signal);frontendIdentity=frontend.identity;
    prepared=frontend.prepare(PROMPT_TEXT,"zh",PROMPT_VOICE);
    const alternate=frontend.prepare(PROMPT_TEXT,"zh","wei"),changed=frontend.prepare("2026年12月30日。","zh","hao");
    if(prepared.prompt.normalized!==alternate.prompt.normalized||prepared.reference.x[0]===alternate.reference.x[0]||changed.prompt.normalized===prepared.prompt.normalized)throw Error("切换声音或真实中文前处理未生效");
    auxiliary=[summarizePrepared(alternate,buildPromptBranches(model,alternate)),summarizePrepared(changed,buildPromptBranches(model,changed))];
    frontendMs=performance.now()-t;
  }finally{frontend?.close();frontend=null;}
  signal?.throwIfAborted();const branches=buildPromptBranches(model,prepared),info=summarizePrepared(prepared,branches);
  onStatus("执行真实中文与音色条件前缀的独立 CPU 数学参考（约数十秒）…");
  let t=performance.now();const reference=referenceStream(model,branches.conditioned),cpuReferenceMs=performance.now()-t;
  const cpuAt=i=>({z:reference.z.subarray((i-1)*model.zdim,i*model.zdim),logits:reference.logits.subarray((i-1)*model.events,i*model.events)});
  const expected=guidanceStats(model,cpuAt(info.conditionedTokens),cpuAt(info.voiceLessTokens),branches.settings);
  const {device,adapter}=await adapterContext(),cancel=()=>device.destroy();signal?.addEventListener("abort",cancel,{once:true});
  let kv;
  try{
    signal?.throwIfAborted();onStatus("建立 256-token F16 KV、16/4/1-token prefill 图…");
    kv=await createIncrementalGPU(device,model,{capacity:PROMPT_CAPACITY,batchSizes:[16,4,1],signal});
    const validations=[],phaseMs={};
    async function fill(to,label){
      const begin=performance.now();let last;
      while(kv.position<to){
        signal?.throwIfAborted();const pos=kv.position,n=to-pos>=16?16:to-pos>=4?4:1;
        const chunk=await kv.append(branches.conditioned.slice(pos,pos+n));
        validations.push({phase:label,...compareChunk(model,chunk,reference,pos,n)});
        last={z:chunk.z.slice(-model.zdim),logits:chunk.logits.slice(-model.events)};
        onStatus("真实中文前缀 GPU 数值校验 "+kv.position+"/"+info.conditionedTokens+" token…");
      }
      phaseMs[label]=performance.now()-begin;return last;
    }
    const v=await fill(info.voiceLessTokens,"voice-less"),c=await fill(info.conditionedTokens,"reference-voice");
    const actual=guidanceStats(model,c,v,branches.settings),conditionGuidance=compareGuidance(actual,expected);
    const gapPeak=actual.gap.reduce((best,p,i)=>p>actual.gap[best]?i:best,0);
    // Measure no-readback prefix separately; not generation/RTF.
    kv.reset();t=performance.now();
    while(kv.position<info.conditionedTokens){signal?.throwIfAborted();const pos=kv.position,left=info.conditionedTokens-pos,n=left>=16?16:left>=4?4:1;await kv.append(branches.conditioned.slice(pos,pos+n),{diagnostic:false});}
    const prefillMs=performance.now()-t;
    return {status:"pass",kind:"neutts-official-frontend-conditioned-prefill",modelInference:false,linguisticSpeech:false,modelRevision:MODEL_REVISION,frontendIdentity,frontendSource:"official-wasm-written-text-normalizer-make-prompt-load-voice-x-of-y",adapter,...info,auxiliary,frontendMs,cpuReferenceMs,phaseMs,prefillMs,setupMs:kv.setupMs,kvBytes:kv.kvBytes,cacheBanks:kv.cacheBanks,capacity:kv.capacity,validation:validations,guidance:conditionGuidance,referenceGapPeakSlot:gapPeak,referenceGapClasses:actual.gap.length,referenceGapSampled:false,intermediateReadbacksDuringGraph:0,testedAt:new Date().toISOString()};
  }finally{kv?.destroy();signal?.removeEventListener("abort",cancel);device.destroy();}
}
