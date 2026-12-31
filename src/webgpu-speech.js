// Experimental end-to-end Chinese speech. Official WASM text/voice frontend,
// JS event grammar/sampling and CFG, GPU backbone/flow/decoder. Never falls
// back to native/WASM speech generation. Not yet the production reader engine.
import {readModel,MODEL_REVISION} from "./model.js";
import {BACKBONE_FILE,compareBackbone} from "./backbone-reference.js";
import {loadIncrementalModel} from "./incremental-reference.js";
import {loadFlowModel,flowCPU,FLOW_TOLERANCE} from "./flow-reference.js";
import {DECODER_FILE,loadDecoder,decoderCPU,compareDecoder,pcmStats,decoderLayout} from "./decoder-reference.js";
import {adapterContext} from "./webgpu-probe.js";
import {loadBrowserFrontend} from "./frontend-bridge.js";
import {createIncrementalGPU} from "./webgpu-incremental.js";
import {createFlowGPU} from "./webgpu-flow.js";
import {createDecoderGPU} from "./webgpu-decoder.js";
import {PROMPT_TEXT,PROMPT_VOICE,buildPromptBranches,summarizePrepared} from "./prompt-conditioning.js";
import {generateSpeech} from "./speech-generation.js";
export async function probeSpeech(onStatus=()=>{},signal){
  signal?.throwIfAborted();const started=performance.now();
  onStatus("读取并校验两份真实 NeuTTS 模型权重…");
  const bb=await readModel(BACKBONE_FILE),db=await readModel(DECODER_FILE),model=loadIncrementalModel(bb),flow=loadFlowModel(bb),decoder=loadDecoder(bb,db);
  let frontend,prepared,frontendIdentity,t=performance.now();
  try{frontend=await loadBrowserFrontend(bb,signal);frontendIdentity=frontend.identity;prepared=frontend.prepare(PROMPT_TEXT,"zh",PROMPT_VOICE);}finally{frontend?.close();frontend=null;}
  const frontendMs=performance.now()-t,info=summarizePrepared(prepared,buildPromptBranches(model,prepared));
  const {device,adapter}=await adapterContext(),cancel=()=>device.destroy();signal?.addEventListener("abort",cancel,{once:true});
  let c,v,head,graph;
  try{
    onStatus("编译真实 NeuTTS WebGPU 双分支 KV 与 Flow Head…");
    const options={capacity:1024,batchSizes:[16,4,1],signal};
    c=await createIncrementalGPU(device,model,options);v=await createIncrementalGPU(device,model,options);head=await createFlowGPU(device,flow,signal);
    const setupMs=c.setupMs+v.setupMs+head.setupMs,kvBytes=c.kvBytes+v.kvBytes;
    // Retain only the first independently checkable flow input/output; CPU
    // mathematical verification takes place AFTER measuring the GPU path.
    let firstFlow;
    const tracedFlow={async generate(z,noise){const r=await head.generate(z,noise);if(!firstFlow)firstFlow={z:z.slice(),noise:noise.slice(),latent:r.latent.slice()};return r;}};
    const g=await generateSpeech(model,prepared,{c,v,flow:tracedFlow,signal,onStatus});
    const submissions=c.submissions+v.submissions;
    c.destroy();c=null;v.destroy();v=null;head.destroy();head=null;
    onStatus("已生成完整事件流，使用参考声音预热并解码真实 GPU 声学帧…");
    const warmY=prepared.reference.y.slice(-Math.min(72,prepared.reference.frames)*decoder.d),layout=decoderLayout(decoder,g.latents,warmY);
    graph=await createDecoderGPU(device,decoder,g.latents,signal,{warmY});
    t=performance.now();const actual=await graph.run(),decoderMs=performance.now()-t;
    const cut=g.unitTiming[0].startSlot*480,pcm=actual.pcm.slice(cut);
    const preTrim=pcmStats(actual.pcm,g.frameCount,decoder);if(!pcm.length||!pcm.every(Number.isFinite))throw Error("去除领先静音后 PCM 无效");
    let sum=0,peak=0;for(const x of pcm){sum+=x*x;peak=Math.max(peak,Math.abs(x));}
    const rms=Math.sqrt(sum/pcm.length);if(rms<1e-5||peak>1.000001)throw Error("中文 PCM 静音或振幅异常");
    const seconds=pcm.length/decoder.sr,firstMs=performance.now()-started,computeMs=g.prefillMs+g.generationMs+decoderMs;
    const decoderSetupMs=graph.setupMs,decoderActivationBytes=graph.activationBytes;graph.destroy();graph=null;
    onStatus("中文 EOS 完成，校验实际 GPU Flow 帧与完整预热解码的独立 CPU 数学参考…");
    t=performance.now();
    const firstFlowCheck=compareBackbone(firstFlow.latent,flowCPU(flow,firstFlow.z,firstFlow.noise).latent,FLOW_TOLERANCE);
    const expected=decoderCPU(decoder,g.latents,{warmY}),validation=compareDecoder(actual,expected),cpuReferenceMs=performance.now()-t;
    signal?.throwIfAborted();
    const {latents,...generation}=g;
    return {pcm,report:{status:"pass",kind:"neutts-webgpu-zh-end-to-end",backend:"webgpu",modelInference:true,linguisticSpeech:true,modelRevision:MODEL_REVISION,frontendIdentity,adapter,frontendBackend:"official-wasm-text-and-voice-only",samplingBackend:"js-timed-grammar-cfg-seeded-categorical",acousticBackend:"webgpu",decoderBackend:"webgpu",production:false,streaming:false,...info,...generation,setupMs,kvBytes,submissions,frontendMs,decoderSetupMs,decoderMs,decoderActivationBytes,warmFrames:layout.warm,seanetWarmFrames:layout.tail,decoderWindow:decoder.window,trimSamples:cut,untrimmedSamples:preTrim.samples,samples:pcm.length,sampleRate:decoder.sr,seconds,rms,peak,firstMs,computeMs,rtf:computeMs/(1000*seconds),coldRTF:firstMs/(1000*seconds),cpuReferenceMs,firstFlowCheck,validation,subjectiveListening:"not tested",testedAt:new Date().toISOString()}};
  }finally{graph?.destroy();head?.destroy();c?.destroy();v?.destroy();signal?.removeEventListener("abort",cancel);device.destroy();}
}
