// Dedicated worker's opt-in NeuTTS GPU session. Weights, official frontend,
// two KV sessions and Flow pipelines are reused across utterances; KV history
// is reset per independent fragment. No CPU acoustic synthesis fallback.
import {readModel,MODEL_REVISION,RUNTIME_VERSION,voiceFor} from "./model.js";
import {BACKBONE_FILE} from "./backbone-reference.js";
import {loadIncrementalModel} from "./incremental-reference.js";
import {loadFlowModel} from "./flow-reference.js";
import {DECODER_FILE,loadDecoder,pcmStats} from "./decoder-reference.js";
import {adapterContext} from "./webgpu-probe.js";
import {loadBrowserFrontend} from "./frontend-bridge.js";
import {createIncrementalGPU} from "./webgpu-incremental.js";
import {createFlowGPU} from "./webgpu-flow.js";
import {createDecoderGPU,createDecoderResources} from "./webgpu-decoder.js";
import {generateSpeech,SpeechLimitError} from "./speech-generation.js";
import {webgpuRuntimeIdentity,GPU_READER_VERSION,GPU_READER_CAP} from "./webgpu-reader-config.js";
import {alignReaderFragment,fragmentNeedsSplit,splitReaderRange} from "./webgpu-reader-segments.js";
import {isSpeakableText} from "./reading.js";
export async function createWebGPUReader(onStatus=()=>{},signal){
  const started=performance.now(),resources=createDecoderResources();let frontend,device,adapter,c,v,head,closed=false,lost=null,gpuError=null,busy=false,requests=0;
  const onError=e=>{gpuError=e.error||Error("WebGPU 推理错误");};
  const destroy=()=>{if(closed)return;closed=true;head?.destroy();v?.destroy();c?.destroy();resources.destroy();frontend?.close();device?.removeEventListener("uncapturederror",onError);device?.destroy();};
  const check=()=>{signal?.throwIfAborted();if(closed||lost||gpuError)throw Error("WebGPU 会话已失效，请停止朗读并重新初始化，或手动切换 WASM："+(lost?.message??gpuError?.message??""));};
  try{
    onStatus("正在读取并验证 NeuTTS 官方权重…");
    const bb=await readModel(BACKBONE_FILE),db=await readModel(DECODER_FILE),model=loadIncrementalModel(bb),flow=loadFlowModel(bb),decoder=loadDecoder(bb,db);
    frontend=await loadBrowserFrontend(bb,signal);check();
    ({device,adapter}=await adapterContext());
    if(adapter.isFallbackAdapter!==false)throw Error("WebGPU 未提供已确认的硬件适配器，请切换 NeuTTS WASM");
    device.addEventListener("uncapturederror",onError);device.lost.then(info=>{if(!closed)lost=info;});
    onStatus("正在初始化 NeuTTS WebGPU · 双分支 KV 与 Flow Head…");
    const options={capacity:1024,batchSizes:[16,4,2,1],signal};
    c=await createIncrementalGPU(device,model,options);v=await createIncrementalGPU(device,model,options);head=await createFlowGPU(device,flow,signal);check();
    const metadata={backend:"webgpu",device:"webgpu",threads:0,identity:await webgpuRuntimeIdentity(frontend.identity),frontendIdentity:frontend.identity,readerVersion:GPU_READER_VERSION,modelRevision:MODEL_REVISION,runtimeVersion:RUNTIME_VERSION,adapter,initMs:performance.now()-started,already:false};
    async function synthesize({text,voice,language},onChunk){
      check();if(busy)throw Error("WebGPU 同一会话不允许并发合成");
      if(typeof text!=="string"||text.length>300||text.includes("\0")||!isSpeakableText(text))throw Error("无效的朗读段落");
      const chosen=voiceFor(text,voice,language),requestStart=performance.now(),parts=[],timings=[],fragments=[];
      let samples=0,firstMs=null,rawWordCount=0,retries=0;busy=true;
      const requestIndex=++requests;
      async function process(range,depth=0){
        check();const part=text.slice(range.start,range.end);if(!isSpeakableText(part))return;
        if(depth>12||fragments.length>=32)throw Error("WebGPU 段落过长；请缩短朗读段落或切换 WASM");
        async function split(){
          const halves=splitReaderRange(text,range);if(!halves)throw Error("WebGPU 无法在保留原文的情况下继续分段，请手动切换 WASM");
          for(const half of halves)await process(half,depth+1);
        }
        // Avoid asking the frontend to normalize an excessive long fragment.
        if(part.length>100){await split();return;}
        const prepared=frontend.prepare(part,chosen.language,chosen.voice);
        if(fragmentNeedsSplit(prepared)){const halves=splitReaderRange(text,range);if(halves){for(const half of halves)await process(half,depth+1);return;}}
        c.reset();v.reset();
        let g;
        try{g=await generateSpeech(model,prepared,{c,v,flow:head,signal,maxFrames:GPU_READER_CAP,promptCapacity:700,mergeForced:true});}
        catch(error){if(error instanceof SpeechLimitError){retries++;await split();return;}throw error;}
        check();
        const warmY=prepared.reference.y.slice(-Math.min(72,prepared.reference.frames)*decoder.d);
        let graph,pcm,decoderMs,decoderSetupMs,decoderWeightBytes,readbackBytes;
        try{
          graph=await createDecoderGPU(device,decoder,g.latents,signal,{warmY,resources,pcmOnly:true});
          decoderSetupMs=graph.setupMs;decoderWeightBytes=graph.weightBytes;readbackBytes=graph.readbackBytes;
          const t=performance.now(),actual=await graph.run();decoderMs=performance.now()-t;
          pcmStats(actual.pcm,g.frameCount,decoder);
          pcm=actual.pcm.slice(g.unitTiming[0].startSlot*480);if(!pcm.length||!pcm.some(x=>Math.abs(x)>1e-5))throw Error("WebGPU 合成空音频或静音");
        }finally{graph?.destroy();}
        check();
        const seconds=pcm.length/24000,alignment=alignReaderFragment(part,prepared,g,seconds,range.start,samples/24000);
        if(samples+pcm.length>31*24000)throw Error("音频超过单段 31 秒限制");
        rawWordCount+=alignment.rawWordCount;timings.push(...alignment.timings);
        parts.push(pcm);samples+=pcm.length;
        fragments.push({start:range.start,end:range.end,sourceLength:part.length,units:prepared.prompt.wordCount,frames:g.frameCount,flowFrames:g.flowCount,eos:g.eos,seconds,prefillMs:g.prefillMs,generationMs:g.generationMs,decoderMs,decoderSetupMs,decoderWeightBytes,readbackBytes});
        if(firstMs===null)firstMs=performance.now()-requestStart;
        if(onChunk)onChunk(pcm.slice(),{timings:alignment.timings,sourceLength:text.length}); // complete, verified fragment only
      }
      try{
        await process({start:0,end:text.length});check();
        if(!samples||firstMs===null)throw Error("WebGPU 未生成可播放音频");
        const pcm=new Float32Array(samples);let offset=0;for(const part of parts){pcm.set(part,offset);offset+=part.length;}
        const totalMs=performance.now()-requestStart,seconds=samples/24000;
        return {pcm,sampleRate:24000,timings,metrics:{backend:"webgpu",device:"webgpu",threads:0,language:chosen.language,firstMs,totalMs,seconds,rtf:totalMs/1000/seconds,rawWordCount,readerVersion:GPU_READER_VERSION,requestIndex,fragments,retries,adapter,streamingGranularity:"complete-fragment"}};
      }catch(error){if(!(error instanceof SpeechLimitError)&&(lost||gpuError)){destroy();}throw error;}
      finally{busy=false;}
    }
    return {metadata,synthesize,destroy};
  }catch(error){destroy();throw error;}
}
