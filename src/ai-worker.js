// NeuTTS-only worker. The trusted runtime is built from upstream C/C++ and hosted
// alongside this application. No remote inference, no system voice fallback.
import {MODEL_ASSETS,MODEL_REVISION,RUNTIME_VERSION,readModel,voiceFor,modelStatus} from "./model.js";
import {isSpeakableText} from "./reading.js";
import {alignTimings} from "./timing.js";
import {runtimeMode,supportsThreads,fetchModeManifest} from "./runtime-config.js";
let runtime,metadata,gpuRuntime;
let queue=Promise.resolve();
const status=message=>self.postMessage({type:"status",message});
async function load(device){
  const mode=runtimeMode(device),root=new URL("../"+mode.directory+"/",import.meta.url);
  if(device==="webgpu"){
    if(runtime)throw Error("切换后端需要新的 Worker");
    if(gpuRuntime)return {...gpuRuntime.metadata,already:true,initMs:0};
    const {createWebGPUReader}=await import("./webgpu-reader.js");
    gpuRuntime=await createWebGPUReader(status);
    return gpuRuntime.metadata;
  }
  if(gpuRuntime)throw Error("切换后端需要新的 Worker");
  if(mode.threads>1&&!supportsThreads())throw Error("多线程 WASM 需要 COOP/COEP 跨域隔离与 SharedArrayBuffer");
  if(runtime){if(metadata.device!==mode.device)throw Error("切换线程数需要新的 Worker");return {already:true,initMs:0,backend:"wasm",identity:metadata.identity,device:mode.device,threads:mode.threads};}
  const started=performance.now();
  if(typeof WebAssembly!=="object")throw Error("此设备不支持 WebAssembly");
  status("正在检查 NeuTTS WASM 运行组件…");
  const manifest=await fetchModeManifest(mode,RUNTIME_VERSION,MODEL_REVISION);
  if(!(await modelStatus()).ready)throw Error("请先下载或导入两份通过校验的 NeuTTS Mini 1 权重");
  status("正在加载 NeuTTS WASM 及语言资源…");
  const {default:createModule}=await import(new URL("neutts.mjs",root).href);
  let startupLog="";
  let module;
  try{
    module=await createModule({locateFile:name=>new URL(name,root).href,print:()=>{},printErr:message=>{startupLog=(startupLog+" "+String(message)).slice(-800);}});
  }catch(error){throw Error("WASM 组件启动失败："+error.message+(startupLog?" · "+startupLog:""));}

  if(module.ccall("nr_version","string",[],[])!==RUNTIME_VERSION)throw Error("NeuTTS C ABI 版本不匹配");
  status("正在验证并读取两个 GGUF 模型…");
  module.FS.mkdir("/models");
  for(const name of Object.keys(MODEL_ASSETS)){
    const bytes=await readModel(name);
    module.FS.writeFile("/models/"+name,bytes,{canOwn:true});
  }
  status("正在初始化 NeuTTS Mini 1 · WASM CPU · "+mode.threads+" 线程…");
  const code=module.ccall("nr_open","number",["number"],[mode.threads]);
  if(code!==0)throw Error(module.ccall("nr_error","string",[],[])||"模型初始化失败");
  let voices;
  try{voices=JSON.parse(module.FS.readFile("/voices/voices.json",{encoding:"utf8"}));}catch{throw Error("未找到官方声音资源");}
  runtime=module;metadata={voices,identity:manifest.identity,device:mode.device,threads:mode.threads};
  return {already:false,initMs:performance.now()-started,backend:"wasm",identity:manifest.identity,device:mode.device,threads:mode.threads};
}
function synthesize({text,voice,language},onChunk){
  if(typeof text!=="string"||!text.trim()||text.length>300||text.includes("\0"))throw Error("无效的朗读段落");
  const chosen=voiceFor(text,voice,language),meta=metadata.voices[chosen.voice];
  if(!meta||meta.language!==chosen.language||typeof meta.transcript!=="string")throw Error("官方音色或语言资源尚未安装");
  const chunks=[],words=[];let samples=0,firstMs=null;const started=performance.now();
  runtime.onNeuAudio=chunk=>{if(firstMs===null)firstMs=performance.now()-started;samples+=chunk.length;if(samples>24000*31)throw Error("音频超过单段限制");chunks.push(chunk);if(onChunk){const copy=chunk.slice();onChunk(copy);}};
  runtime.onNeuWord=(text,start,end)=>words.push({text,start,end});
  try{
    const code=runtime.ccall("nr_synth","number",["string","string","string","string"],[text,chosen.language,chosen.voice,meta.transcript]);
    if(code!==0)throw Error(runtime.ccall("nr_error","string",[],[])||"NeuTTS 合成失败");
  }finally{runtime.onNeuAudio=null;runtime.onNeuWord=null;}
  if(!samples)throw Error("NeuTTS 未返回音频");
  const pcm=new Float32Array(samples);let offset=0;
  for(const chunk of chunks){pcm.set(chunk,offset);offset+=chunk.length;}
  if(!pcm.every(Number.isFinite)||!pcm.some(x=>Math.abs(x)>1e-6))throw Error("NeuTTS 返回无效或静音音频");
  const totalMs=performance.now()-started,seconds=samples/24000;
  return {pcm,sampleRate:24000,timings:alignTimings(text,words,seconds),metrics:{backend:"wasm",device:metadata.device,threads:metadata.threads,language:chosen.language,firstMs,totalMs,seconds,rtf:totalMs/1000/seconds,rawWordCount:words.length}};
}
self.onmessage=event=>{
  const request=event.data;
  queue=queue.then(async()=>{
    try{
      if(request.type!=="init"&&!isSpeakableText(request.text))throw Error("无可朗读文字，跳过独立符号");
      const init=await load(request.device);
      if(request.type==="init"){self.postMessage({type:"result",id:request.id,data:init});return;}
      const onChunk=request.stream?(pcm,info)=>self.postMessage({type:"chunk",id:request.id,pcm,info},[pcm.buffer]):null;
      const data=request.device==="webgpu"?await gpuRuntime.synthesize(request,onChunk):synthesize(request,onChunk);
      self.postMessage({type:"result",id:request.id,data:{...data,init}},[data.pcm.buffer]);
    }catch(error){if(request.device==="webgpu"){gpuRuntime?.destroy();gpuRuntime=null;}self.postMessage({type:"error",id:request.id,message:String(error.message||error).slice(0,500)});}
  });
};
