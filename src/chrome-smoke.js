// Acceptance page uses the SAME NeuralSpeech + worker as the real reader.
import {probeNeuTTSWebGPU} from "./webgpu-probe.js";
import {probeBackbone} from "./webgpu-backbone.js";
import {probeIncremental} from "./webgpu-incremental.js";
import {probeSpeech} from "./webgpu-speech.js";
import {probePrompt} from "./webgpu-prompt.js";
import {probeDecoder} from "./webgpu-decoder.js";
import {probeFlowFeedback} from "./webgpu-flow.js";
import {runReaderAcceptance,runWarmAcceptance} from "./reader-acceptance.js";
import {NeuralSpeech} from "./engines.js";
import {modelStatus,saveAsset,RUNTIME_VERSION,MODEL_REVISION,MODEL_ASSETS} from "./model.js";
import {pcm16,wavBlob} from "./wav.js";
import {runtimeMode,supportsThreads,fetchModeManifest} from "./runtime-config.js";
import {validateChinesePCM} from "./smoke-validation.js";
const $=id=>document.getElementById(id);
const result=$("smoke-result"),status=$("smoke-status");
let manifest=null,ready=false,working=false,generation=0,uploading=false,blobURL=null,readerController=null,decoderURL=null,speechURL=null;
const speech=new NeuralSpeech(message=>{if(working)status.textContent=message;});
function controls(){
  $("smoke-run").disabled=!ready||!manifest||working||uploading;
  $("smoke-cancel").disabled=!working;
  $("smoke-gpu").disabled=!ready||working||uploading;
  $("smoke-backbone").disabled=!ready||working||uploading;
  $("smoke-incremental").disabled=!ready||working||uploading;
  $("smoke-speech").disabled=!ready||working||uploading;
  $("smoke-prompt").disabled=!ready||working||uploading;
  $("smoke-decoder").disabled=!ready||working||uploading;
  $("smoke-flow").disabled=!ready||working||uploading;
  for(const id of ["smoke-reader","smoke-warm"])$(id).disabled=!ready||!manifest||working||uploading;
  for(const id of ["smoke-text","smoke-voice","smoke-files","smoke-device","smoke-stream"])$(id).disabled=working||uploading;
}
function clearAudio(){
  if(blobURL)URL.revokeObjectURL(blobURL);blobURL=null;
  $("smoke-audio").pause();$("smoke-audio").removeAttribute("src");$("smoke-audio").load();$("smoke-audio").hidden=true;
  $("smoke-wav").hidden=true;$("smoke-wav").removeAttribute("href");
  delete result.dataset.report;
}
function state(value,message){result.dataset.state=value;result.textContent=message;}
async function refresh(){
  try{
    const m=await modelStatus();ready=m.ready;
    $("smoke-model").textContent=m.ready?"两份权重已就绪（78.5 MB）":"请导入两份模型文件";
    $("smoke-model").dataset.ready=String(m.ready);
  }catch(error){ready=false;$("smoke-model").textContent=error.message;}
  controls();
}
$("smoke-files").onchange=async event=>{
  const files=[...event.target.files];event.target.value="";
  if(!files.length||working)return;
  uploading=true;controls();state("importing","正在逐一校验官方 GGUF 文件…");
  try{
    for(const file of files){if(!Object.hasOwn(MODEL_ASSETS,file.name))throw Error("无效模型文件名："+file.name);status.textContent="SHA-256: "+file.name;await saveAsset(file.name,file);}
    speech.disposeWorker();await refresh();state("ready",ready?"权重校验及缓存成功，可运行真实推理。":"请继续导入缺少的权重。");
  }catch(error){state("error",error.message);}
  finally{uploading=false;controls();}
};
$("smoke-run").onclick=async()=>{
  if(!ready||!manifest||working||uploading)return;
  const text=$("smoke-text").value.trim(),voice=$("smoke-voice").value,device=$("smoke-device").value,stream=$("smoke-stream").checked;
  if(!/\p{Script=Han}/u.test(text)||text.length>80){state("error","请输入 1–80 字中文文本");return;}
  working=true;controls();clearAudio();const token=++generation;state("running","正在启动新的 NeuTTS Worker（音频缓存已绕过）…");
  speech.stop();speech.disposeWorker();
  try{
    const init=await speech.initialize(device);
    if(generation!==token)return;
    status.textContent="正在合成："+text;
    const started=performance.now(),parts=[];let firstChunkMs=null;
    const data=await speech.synthesize(text,{language:"zh",voice,device},false,stream?pcm=>{if(firstChunkMs===null)firstChunkMs=performance.now()-started;parts.push(pcm);}:null);
    let streamMetrics=null;
    if(stream){let offset=0;for(const part of parts){for(let i=0;i<part.length;i++)if(part[i]!==data.pcm[offset+i])throw Error("流式 PCM 与最终 PCM 不一致");offset+=part.length;}
      if(!parts.length||offset!==data.pcm.length)throw Error("分块传输缺失或长度错误");streamMetrics={chunks:parts.length,samples:offset,firstChunkMs};}
    if(generation!==token)return;
    const checked=validateChinesePCM(data,device==="webgpu"?"webgpu":"wasm");
    const blob=wavBlob([pcm16(data.pcm)],data.sampleRate);blobURL=URL.createObjectURL(blob);
    $("smoke-audio").src=blobURL;$("smoke-audio").hidden=false;$("smoke-wav").href=blobURL;$("smoke-wav").hidden=false;
    const report={testedAt:new Date().toISOString(),browser:navigator.userAgent,modelRevision:MODEL_REVISION,runtimeVersion:RUNTIME_VERSION,runtimeIdentity:init.identity,backend:init.backend,device,threads:init.threads,...(device==="webgpu"?{readerVersion:data.metrics.readerVersion,adapter:data.metrics.adapter,fragments:data.metrics.fragments,retries:data.metrics.retries,streamingGranularity:data.metrics.streamingGranularity}:{}),isolated:supportsThreads(),hardwareConcurrency:navigator.hardwareConcurrency,language:"zh",voice,text,initMs:init.initMs,stream:streamMetrics,...checked};
    result.dataset.report=JSON.stringify(report);
    state("pass",`中文合成通过 · ${report.backend==="webgpu"?"硬件 WebGPU":report.threads+" 线程"} · ${report.seconds.toFixed(2)} 秒音频 · ${report.sampleRate} Hz\n初始化 ${(report.initMs/1000).toFixed(2)} s · 首块 ${report.firstMs.toFixed(0)} ms · 合成 ${(report.totalMs/1000).toFixed(2)} s\nRTF ${report.rtf.toFixed(3)} · 词时间戳 ${report.rawWordCount} 个 / 对齐 ${report.alignedRanges} 处 · 有效 PCM ${report.samples} 个采样点`);
    status.textContent="实际 NeuTTS 合成完成。请播放并确认中文发音、声音与原文。";
  }catch(error){if(generation===token){state("error",error.message);status.textContent="未通过真实推理验收";}}
  finally{if(generation===token){working=false;controls();}}
};
$("smoke-cancel").onclick=()=>{if(!working)return;generation++;readerController?.abort();for(const id of ["smoke-decoder-result","smoke-prompt-result","smoke-speech-result"]){const node=$(id);if(node.dataset.state==="running"){node.dataset.state="waiting";node.textContent="已取消验收";}}speech.stop();speech.disposeWorker();working=false;state("waiting","已取消推理");status.textContent="可以重新运行";controls();};
async function runReader(warm){
  if(!ready||!manifest||working||uploading)return;
  working=true;controls();clearAudio();const token=++generation;
  readerController=new AbortController();const node=$("smoke-reader-result");node.dataset.state="running";delete node.dataset.report;
  const device=$("smoke-device").value;
  try{
    const run=warm?runWarmAcceptance:runReaderAcceptance;
    const report=await run(speech,device,{signal:readerController.signal,onStatus:text=>{if(token===generation)node.textContent=text;}});
    if(token!==generation)return;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=warm?`缓存命中 ${report.items.length}/${report.items.length} · 未初始化 Worker · ${(report.elapsedMs).toFixed(1)} ms`:`连续播放 ${report.segments.length} 段 · 跳过 ${report.skippedSymbols.length} 个独立符号 · 首段排程 ${report.firstScheduledMs.toFixed(0)} ms · 计划停顿 ${report.plannedPauseTotalMs} ms · 最大额外等待 ${report.unplannedGapMaxMs.toFixed(0)} ms · 内部缓冲 ${report.underruns} 次 · 朗读中与停顿中暂停检查通过。`;
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
}
$("smoke-reader").onclick=()=>runReader(false);
$("smoke-warm").onclick=()=>runReader(true);
$("smoke-gpu").onclick=async()=>{
  if(!ready||working||uploading)return;
  working=true;controls();speech.stop();speech.disposeWorker();const token=++generation;
  readerController=new AbortController();const node=$("smoke-gpu-result");node.dataset.state="running";delete node.dataset.report;
  try{
    const report=await probeNeuTTSWebGPU(text=>{if(token===generation)node.textContent=text;},readerController.signal);
    if(token!==generation)return;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=`${report.results.length}/5 个真实 Q8_0 张量算子通过。${report.adapter.isFallbackAdapter===true?"软件适配器（不代表硬件 GPU 加速）":"适配器数值验证完成"}。不是完整模型推理。\n`+report.results.map(r=>`${r.tensor}: ${r.rows}×${r.cols} · 派发 ${r.medianMs.toFixed(2)}ms · 读回 ${r.medianReadbackMs.toFixed(2)}ms · 相对 L2 ${r.relativeL2.toExponential(2)}`).join("\n");
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
};
$("smoke-backbone").onclick=async()=>{
  if(!ready||working||uploading)return;
  working=true;controls();speech.stop();speech.disposeWorker();const token=++generation;
  readerController=new AbortController();const node=$("smoke-backbone-result");node.dataset.state="running";delete node.dataset.report;
  try{
    const report=await probeBackbone(text=>{if(token===generation)node.textContent=text;},readerController.signal);
    if(token!==generation)return;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=`主干 ${report.physicalLayers} 个物理层、${report.scheduledLayers} 次层计算与 Z 投影数值通过。8 个受控 token 嵌入，GPU 驻留，中间读回 0 次。\n中位前向 ${report.medianMs.toFixed(2)}ms · 诊断读回 ${report.medianReadbackMs.toFixed(2)}ms · 最终相对 L2 ${report.projection.relativeL2.toExponential(2)}。${report.adapter.isFallbackAdapter===true?"软件适配器。":""}尚非语音合成。`;
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
};
$("smoke-incremental").onclick=async()=>{
  if(!ready||working||uploading)return;
  working=true;controls();speech.stop();speech.disposeWorker();const token=++generation;
  readerController=new AbortController();const node=$("smoke-incremental-result");node.dataset.state="running";delete node.dataset.report;
  try{
    const report=await probeIncremental(text=>{if(token===generation)node.textContent=text;},readerController.signal);
    if(token!==generation)return;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=`F16 KV 缓存 ${report.cacheBanks} 组 · 4-token prefill + 8 次单步 · 重置与全单步数值通过。事件 logits ${report.eventClasses} 维，无语音采样。\nPrefill 中位 ${report.medianPrefillMs.toFixed(2)} ms · 单步中位 ${report.medianStepMs.toFixed(2)} ms · KV 分配 ${(report.kvBytes/1048576).toFixed(2)} MiB。${report.adapter.isFallbackAdapter===true?"软件适配器。":""}前向阶段无中间读回。`;
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
};
$("smoke-flow").onclick=async()=>{
  if(!ready||working||uploading)return;
  working=true;controls();speech.stop();speech.disposeWorker();const token=++generation;
  readerController=new AbortController();const node=$("smoke-flow-result");node.dataset.state="running";delete node.dataset.report;
  try{
    const report=await probeFlowFeedback(text=>{if(token===generation)node.textContent=text;},readerController.signal);
    if(token!==generation)return;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=`实际 GPU Flow Head 生成并反馈 ${report.generatedFrames} 个 ${report.latentWidth} 维声学潜变量 · 每帧 ${report.flowSteps} 步。中位 Flow 前向 ${report.medianFlowMs.toFixed(2)} ms。阶段边界诊断读回；没有自由事件采样、中文前处理或 PCM 解码。`;
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
};
$("smoke-decoder").onclick=async()=>{
  if(!ready||working||uploading)return;
  working=true;controls();speech.stop();speech.disposeWorker();const token=++generation;
  const node=$("smoke-decoder-result"),audio=$("smoke-decoder-audio"),link=$("smoke-decoder-wav");
  audio.pause();audio.removeAttribute("src");audio.load();audio.hidden=true;link.hidden=true;link.removeAttribute("href");
  if(decoderURL)URL.revokeObjectURL(decoderURL);decoderURL=null;
  readerController=new AbortController();node.dataset.state="running";delete node.dataset.report;
  try{
    const {report,pcm}=await probeDecoder(text=>{if(token===generation)node.textContent=text;},readerController.signal);
    if(token!==generation)return;
    decoderURL=URL.createObjectURL(wavBlob([pcm16(pcm)],report.sampleRate));
    audio.src=decoderURL;audio.hidden=false;link.href=decoderURL;link.hidden=false;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=`实际 GPU 声学帧 → ${report.samples} 样本 · ${report.sampleRate} Hz · ${report.seconds.toFixed(2)} 秒。解码中位 ${report.medianMs.toFixed(2)} ms · RTF ${report.decoderRTF.toFixed(3)}（仅解码）。全部检查点数值通过。非语言测试波形，不是中文语音。`;
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
};
$("smoke-prompt").onclick=async()=>{
  if(!ready||working||uploading)return;
  working=true;controls();speech.stop();speech.disposeWorker();const token=++generation;
  const node=$("smoke-prompt-result");readerController=new AbortController();node.dataset.state="running";delete node.dataset.report;
  try{
    const report=await probePrompt(text=>{if(token===generation)node.textContent=text;},readerController.signal);
    if(token!==generation)return;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=`官方 ${report.voice} · ${report.wordCount} 个朗读单元 · ${report.conditionedTokens} 个实际 prefill token · ${report.prefillReferenceFrames} 帧参考声音；所有 KV 层、事件 logits、CFG 和参考间隔概率数值通过。Prefill ${report.prefillMs.toFixed(2)} ms（无诊断读回）。尚未生成中文音频。`;
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
};
$("smoke-speech").onclick=async()=>{
  if(!ready||working||uploading)return;
  working=true;controls();speech.stop();speech.disposeWorker();const token=++generation;
  const node=$("smoke-speech-result"),audio=$("smoke-speech-audio"),link=$("smoke-speech-wav");
  audio.pause();audio.removeAttribute("src");audio.load();audio.hidden=true;link.hidden=true;link.removeAttribute("href");
  if(speechURL)URL.revokeObjectURL(speechURL);speechURL=null;
  readerController=new AbortController();node.dataset.state="running";delete node.dataset.report;
  try{
    const {report,pcm}=await probeSpeech(text=>{if(token===generation)node.textContent=text;},readerController.signal);
    if(token!==generation)return;
    speechURL=URL.createObjectURL(wavBlob([pcm16(pcm)],report.sampleRate));audio.src=speechURL;audio.hidden=false;link.href=speechURL;link.hidden=false;
    node.dataset.report=JSON.stringify(report);node.dataset.state="pass";
    node.textContent=`中文端到端生成完成：${report.text} · ${report.wordCount} 个单元 · ${report.flowCount} 个生成帧 · ${report.seconds.toFixed(2)} 秒 · RTF ${report.rtf.toFixed(3)}（实验计算路径）。请播放试听，确认音质与原文。`;
  }catch(error){if(token===generation){node.dataset.state="error";node.textContent=error.message;}}
  finally{if(token===generation){readerController=null;working=false;controls();}}
};
async function refreshRuntime(){
  const device=$("smoke-device").value;
  manifest=null;$("smoke-runtime").dataset.ready="";controls();
  try{
    const mode=runtimeMode(device);
    if(mode.threads>1&&!supportsThreads())throw Error("多线程需要 COOP/COEP 跨域隔离");
    const m=await fetchModeManifest(mode,RUNTIME_VERSION,MODEL_REVISION);
    if($("smoke-device").value!==device)return;
    manifest=m;$("smoke-runtime").textContent=device==="webgpu"?"官方前处理组件已部署 · 等待硬件 GPU 推理":"WASM "+mode.threads+" 线程组件已部署 · 等待真实推理";$("smoke-runtime").dataset.ready="true";
  }catch(error){if($("smoke-device").value!==device)return;$("smoke-runtime").textContent=error.message;$("smoke-runtime").dataset.ready="false";}
  controls();
}
const params=new URLSearchParams(location.search);
if(["wasm","wasm-mt2","wasm-mt4","webgpu"].includes(params.get("device")))$("smoke-device").value=params.get("device");
$("smoke-stream").checked=params.get("stream")==="1";
$("smoke-device").onchange=()=>{speech.stop();speech.disposeWorker();clearAudio();state("waiting","后端已切换，请运行真实合成");refreshRuntime();};
await refreshRuntime();await refresh();
