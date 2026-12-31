import {get,put,storeAudio,touchAudio,fingerprint} from "./storage.js";
import {MODEL_ID,MODEL_REVISION,RUNTIME_VERSION,voiceFor} from "./model.js";
import {isSpeakableText,nextSpeakableTexts} from "./reading.js";
import {PCMRelay} from "./pcm-relay.js";
import {createPlaybackGap} from "./playback-gap.js";
import {StreamingPlayer} from "./stream-player.js";
import {timingAt} from "./timing.js";
import {runtimeMode,supportsThreads,fetchModeManifest} from "./runtime-config.js";
import {BENCHMARK_CASES} from "./benchmark.js";
const abort=()=>new DOMException("朗读已停止","AbortError");
const skipped=()=>({skipped:true,cacheHit:false,pcm:new Float32Array(0),sampleRate:24000,timings:[],seconds:0,alignedRanges:0,underruns:0});
export class NeuralSpeech {
  constructor(onStatus=()=>{}){this.onStatus=onStatus;this.pending=new Map();this.jobs=new Map();this.seq=0;this.prefetchSeq=0;this.generation=0;this.paused=false;this.stats={syntheses:0,cacheHits:0,workers:0};}
  async unlock(){
    if(!this.context){const C=globalThis.AudioContext||globalThis.webkitAudioContext;if(!C)throw Error("当前浏览器不支持 Web Audio");this.context=new C();}
    if(this.context.state!=="running")await this.context.resume();
  }
  ensureWorker(){
    if(this.worker)return;
    const worker=new Worker(new URL("./ai-worker.js",import.meta.url),{type:"module"});
    this.worker=worker;this.stats.workers++;
    worker.onmessage=e=>{
      if(worker!==this.worker)return;
      const msg=e.data;
      if(msg.type==="status"){this.onStatus(msg.message);return;}
      const job=this.pending.get(msg.id);if(!job)return;
      if(msg.type==="chunk"){try{job.onChunk?.(msg.pcm,msg.info);}catch(error){this.disposeWorker(error);}return;}
      this.pending.delete(msg.id);clearTimeout(job.timer);
      if(msg.type==="result")job.resolve(msg.data);else job.reject(new Error(msg.message));
    };
    worker.onerror=()=>{if(worker===this.worker)this.disposeWorker(new Error("NeuTTS 运行组件加载失败，请检查构建结果和浏览器兼容性。"));};
    worker.onmessageerror=()=>{if(worker===this.worker)this.disposeWorker(new Error("NeuTTS Worker 消息异常"));};
  }
  disposeWorker(error=abort()){
    this.worker?.terminate();this.worker=null;this.initialized=null;this.initializing=null;this.device=null;
    for(const job of this.pending.values()){clearTimeout(job.timer);job.reject(error);}this.pending.clear();
  }
  request(data,onChunk){
    this.ensureWorker();const id=++this.seq;
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>this.disposeWorker(new Error("NeuTTS 推理或初始化超时（180 秒）")),180000);
      this.pending.set(id,{resolve,reject,timer,onChunk});
      try{this.worker.postMessage({id,...data});}catch(e){clearTimeout(timer);this.pending.delete(id);reject(e);}
    });
  }
  async initialize(device="wasm"){
    const mode=runtimeMode(device);
    if(device==="webgpu"&&!globalThis.navigator?.gpu)throw Error("浏览器不支持 WebGPU，请选择 NeuTTS WASM");
    if(mode.threads>1&&!supportsThreads())throw Error("多线程 WASM 需要跨域隔离（COOP/COEP）");
    if(this.device&&this.device!==device){if(this.pending.size)throw Error("请先停止当前推理再切换后端");this.disposeWorker();}
    this.device=device;
    if(this.initialized)return {...this.initialized,already:true,initMs:0};
    if(this.initializing)return this.initializing;
    const task=this.request({type:"init",device}).then(data=>{this.initialized=data;return data;});
    this.initializing=task;
    try{return await task;}finally{if(this.initializing===task)this.initializing=null;}
  }
  async synthesize(text,{voice,device="wasm",language="auto"}={},useCache=true,onChunk=null){
    if(typeof text!=="string")throw Error("无效朗读文本");
    if(!isSpeakableText(text))return skipped();
    const generation=this.generation,mode=runtimeMode(device),chosen=voiceFor(text,voice,language);
    const check=()=>{if(generation!==this.generation)throw abort();};
    if(!useCache){const init=await this.initialize(device);check();const data=await this.request({type:"synth",text,device,...chosen,stream:!!onChunk},onChunk);check();if(device==="webgpu"&&(data.metrics?.backend!=="webgpu"||data.init?.identity!==init.identity))throw Error("WebGPU 运行身份不匹配");this.stats.syntheses++;return {...data,cacheHit:false};}
    // Use the deployed runtime identity to find an audio cache entry before
    // allocating WASM memory or loading GGUF, including after page reload.
    let metadata=this.device===device&&this.initialized?this.initialized:null;
    if(!metadata){const manifest=await fetchModeManifest(mode,RUNTIME_VERSION,MODEL_REVISION);metadata={identity:manifest.identity,backend:manifest.backend,threads:mode.threads};}
    check();
    const key=await fingerprint(new TextEncoder().encode(JSON.stringify([MODEL_ID,MODEL_REVISION,RUNTIME_VERSION,metadata.identity,metadata.backend,...((metadata.threads??1)>1?[metadata.threads]:[]),chosen.language,chosen.voice,text])));
    check();const existing=this.jobs.get(key);if(existing)return existing.join(onChunk);
    const job=new PCMRelay();this.jobs.set(key,job);
    job.promise=(async()=>{
      try{
        const cached=await get("audio",key);
        if(cached?.data?.pcm instanceof Float32Array&&cached.data.pcm.length&&cached.data.sampleRate===24000&&(device!=="webgpu"||cached.data.metrics?.backend==="webgpu"&&cached.data.init?.identity===metadata.identity)){check();this.stats.cacheHits++;touchAudio(key).catch(()=>{});return {...cached.data,cacheHit:true};}
      }catch(error){if(error?.name==="AbortError")throw error;}
      check();const init=await this.initialize(device);check();
      if(init.identity!==metadata.identity)throw Error("运行组件已更新，请重新开始朗读");
      // Foreground can join an in-flight prefetch and get its real PCM prefix
      // without waiting for the whole sentence. Retention bounded to 31 s.
      const data=await this.request({type:"synth",text,device,...chosen,stream:true},(pcm,info)=>job.publish(pcm,info));
      check();if(device==="webgpu"&&(data.metrics?.backend!=="webgpu"||data.init?.identity!==metadata.identity))throw Error("WebGPU 运行身份不匹配");if(job.samples!==data.pcm.length)throw Error("流式 PCM 与完整音频长度不一致");
      this.stats.syntheses++;await storeAudio(key,data);check();return {...data,cacheHit:false};
    })().finally(()=>{if(this.jobs.get(key)===job)this.jobs.delete(key);});
    return job.join(onChunk);
  }
  prefetch(text,options){return this.synthesize(text,options).catch(()=>{});}
  prefetchWindow(texts,options){
    const token=++this.prefetchSeq,generation=this.generation;
    return (async()=>{for(const text of nextSpeakableTexts(texts,0,2)){if(token!==this.prefetchSeq||generation!==this.generation)break;await this.prefetch(text,options);}})();
  }
  async speak(text,options){
    if(!isSpeakableText(text)){options.onBoundary?.(-1,0,1);return skipped();}
    if(options.streaming)return this.speakStreaming(text,options);
    const {rate,onBoundary,onPlaying}=options,generation=this.generation;
    const data=await this.synthesize(text,options);
    if(generation!==this.generation)throw abort();
    const context=this.context;if(!context)throw new Error("音频未解锁");
    if(!this.paused&&context.state!=="running")await context.resume();
    if(generation!==this.generation)throw abort();
    const buffer=context.createBuffer(1,data.pcm.length,data.sampleRate);buffer.copyToChannel(data.pcm,0);
    const source=context.createBufferSource();source.buffer=buffer;source.playbackRate.value=rate;source.connect(context.destination);
    return new Promise((resolve,reject)=>{
      const started=context.currentTime;this.current={source,reject};source.start();onPlaying?.({...data,scheduledAt:started});
      const timer=setInterval(()=>{
        const seconds=Math.min(buffer.duration,Math.max(0,(context.currentTime-started)*rate));
        const word=timingAt(data.timings||[],seconds);
        onBoundary?.(word?.at??-1,word?.len??0,seconds/buffer.duration);
      },40);
      const current=this.current;current.timer=timer;
      source.onended=()=>{clearInterval(timer);source.disconnect();if(this.current===current){this.current=null;onBoundary?.(-1,0,1);resolve({cacheHit:data.cacheHit,metrics:data.metrics,seconds:data.pcm.length/data.sampleRate,alignedRanges:data.timings?.length??0,underruns:0,endAt:started+buffer.duration/rate});}};
    });
  }
  async speakStreaming(text,options){
    if(!isSpeakableText(text)){options.onBoundary?.(-1,0,1);return skipped();}
    const generation=this.generation,context=this.context;
    if(!context)throw Error("音频未解锁");
    if(!this.paused&&context.state!=="running")await context.resume();
    if(generation!==this.generation)throw abort();
    const player=new StreamingPlayer(context,options);
    this.current=player;
    try{
      const data=await this.synthesize(text,options,true,(pcm,info)=>{if(generation===this.generation)player.push(pcm,info);});
      if(generation!==this.generation)throw abort();
      player.finish(data);const playback=await player.done;return {cacheHit:data.cacheHit,metrics:data.metrics,seconds:data.pcm.length/data.sampleRate,alignedRanges:data.timings?.length??0,...playback};
    }catch(error){player.cancel(error);throw error;}
    finally{if(this.current===player)this.current=null;}
  }
  async waitForGap(endAt,ms,{signal}={}){
    if(this.gapWait)throw Error("朗读停顿正在进行");
    const generation=this.generation,gap=createPlaybackGap(this.context,endAt,ms,{isPaused:()=>this.paused,signal});
    this.gapWait=gap;
    try{const result=await gap.done;if(generation!==this.generation)throw abort();return result;}
    finally{if(this.gapWait===gap)this.gapWait=null;}
  }
  pause(){this.paused=true;this.context?.suspend().catch(()=>{});}
  resume(){this.paused=false;this.context?.resume().catch(()=>{});}
  stop(){
    this.generation++;this.prefetchSeq++;this.paused=false;
    if(this.gapWait){const gap=this.gapWait;this.gapWait=null;gap.cancel(abort());}
    if(this.current){const current=this.current;this.current=null;if(current.cancel)current.cancel(abort());else{clearInterval(current.timer);try{current.source.stop();current.source.disconnect();}catch{}current.reject(abort());}}
    if(this.pending.size)this.disposeWorker();
    this.jobs.clear();this.context?.resume().catch(()=>{});
  }
  async benchmark(device="wasm",onProgress=()=>{}){
    this.stop();this.disposeWorker();
    const generation=this.generation;
    const init=await this.initialize(device);
    const cases=BENCHMARK_CASES;
    const results=[];
    for(const item of cases){
      if(generation!==this.generation)throw abort();
      onProgress("正在运行 "+item.language+" 推理测试（"+(results.length+1)+"/"+cases.length+"）…");
      const data=await this.synthesize(item.text,{...item,device},false);
      results.push({...data.metrics,voice:item.voice,alignedRanges:data.timings.length});
    }
    return {at:new Date().toISOString(),initMs:init.initMs,backend:init.backend,identity:init.identity,device:init.device??device,threads:init.threads??1,results};
  }
}
