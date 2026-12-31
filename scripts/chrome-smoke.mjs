// Real end-to-end Chrome test harness. Starts the project's ordinary static
// server (no model-serving paths), new isolated Chrome profile, imports local
// authorized GGUF files over the file input, invokes real WASM synthesis and
// saves the browser's WAV + report. Never connects to user's Chrome session.
import {spawn} from "node:child_process";
import {existsSync} from "node:fs";
import {mkdtemp,mkdir,readFile,writeFile,rm} from "node:fs/promises";
import {tmpdir,homedir} from "node:os";
import path from "node:path";
import {createHash} from "node:crypto";
import {MODEL_ASSETS,MODEL_REVISION,RUNTIME_VERSION} from "../src/model.js";
import {runtimeMode} from "../src/runtime-config.js";
import {CHINESE_CASES} from "../src/benchmark.js";
import {MODEL_Q8_TARGETS} from "../src/webgpu-probe.js";
import {validateRuntimeFiles} from "./runtime-verify.mjs";
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const root=path.resolve(".");
import {validateFrontendFiles} from "./frontend-verify.mjs";
import {PROMPT_TEXT,PROMPT_CAPACITY,PROMPT_TOLERANCE} from "../src/prompt-conditioning.js";
import {webgpuRuntimeIdentity,GPU_READER_VERSION} from "../src/webgpu-reader-config.js";
import {validateSpeechReport} from "../src/speech-validation.js";
import {DECODER_FRAMES,DECODER_TOLERANCE} from "../src/decoder-reference.js";
const speech=process.env.NEUTTS_SMOKE_SPEECH==="1",reader=process.env.NEUTTS_SMOKE_READER==="1",backbone=process.env.NEUTTS_SMOKE_BACKBONE==="1",incremental=process.env.NEUTTS_SMOKE_INCREMENTAL==="1",flow=process.env.NEUTTS_SMOKE_FLOW==="1",decoder=process.env.NEUTTS_SMOKE_DECODER==="1",prompt=process.env.NEUTTS_SMOKE_PROMPT==="1",gpu=process.env.NEUTTS_SMOKE_WEBGPU==="1"||backbone||incremental||flow||decoder||prompt||speech;
const mode=runtimeMode(process.env.NEUTTS_SMOKE_DEVICE||(reader?"wasm-mt4":"wasm")),testCase=CHINESE_CASES.find(c=>c.id===(process.env.NEUTTS_SMOKE_CASE||"baseline"));
const stream=process.env.NEUTTS_SMOKE_STREAM==="1";
const run=process.env.NEUTTS_SMOKE_RUN;
if(!testCase||run&&!/^[a-zA-Z0-9_-]{1,50}$/.test(run))throw Error("未知测试用例或运行编号");
const localModel=path.join(root,"model");
const modelRoot=process.env.NEUTTS_NATIVE_MODEL||(Object.keys(MODEL_ASSETS).every(n=>existsSync(path.join(localModel,n)))?localModel:null)||path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache","huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION);
const binaries=[process.env.CHROME_BIN,"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome","/usr/bin/google-chrome","/usr/bin/chromium","/usr/bin/chromium-browser"].filter(Boolean);
const chromeBin=binaries.find(existsSync);
const out=gpu?path.join(root,"build",speech?"chrome-webgpu-speech":prompt?"chrome-webgpu-prompt":decoder?"chrome-webgpu-decoder":flow?"chrome-webgpu-flow":incremental?"chrome-webgpu-incremental":backbone?"chrome-webgpu-backbone":"chrome-webgpu",run||"latest"):reader?path.join(root,"build","chrome-reader",mode.device,run||"latest"):run||stream||mode.threads!==1||testCase.id!=="baseline"?path.join(root,"build","chrome-perf",mode.device,testCase.id,run||(stream?"stream-latest":"latest")):path.join(root,"build","chrome-smoke");
await mkdir(out,{recursive:true});
// Never leave an old PASS artifact looking like it belongs to the new run.
await Promise.all(["report.json","neutts-chrome-zh.wav","neutts-controlled-webgpu.wav","neutts-webgpu-zh.wav"].map(n=>rm(path.join(out,n),{force:true})));
async function main(){
  if(!chromeBin)throw Error("找不到 Chrome。设置 CHROME_BIN 为本机 Chrome 可执行文件路径");
  const frontendManifest=(prompt||speech||mode.device==="webgpu")?await validateFrontendFiles(path.join(root,"public","neutts-frontend")):null;
  const manifest=mode.device==="webgpu"?{identity:await webgpuRuntimeIdentity(frontendManifest.identity)}:await validateRuntimeFiles(path.join(root,"public",mode.directory));
  const files=Object.keys(MODEL_ASSETS).map(n=>path.resolve(modelRoot,n));
  if(files.some(file=>!existsSync(file)))throw Error("找不到现有授权的 GGUF 权重，请设置 NEUTTS_NATIVE_MODEL 为该模型目录");
  // Hash existing user's authorized weights before starting Chrome. Browser
  // validates them again at import and init; they never go through HTTP.
  for(const file of files){
    const expected=MODEL_ASSETS[path.basename(file)],bytes=await readFile(file);
    if(bytes.length!==expected.size||createHash("sha256").update(bytes).digest("hex")!==expected.sha)throw Error("模型文件 SHA-256 不匹配："+path.basename(file));
  }
  let server,chrome,profile,channel;
  try{
    server=spawn(process.execPath,["serve.mjs"],{cwd:root,env:{...process.env,PORT:"0"},stdio:["ignore","pipe","pipe"]});
    const base=await new Promise((resolve,reject)=>{
      let log="",closed=false;const timer=setTimeout(()=>done(Error("静态服务器启动超时")),10000);
      function done(e,url){if(closed)return;closed=true;clearTimeout(timer);e?reject(e):resolve(url);}
      server.stdout.on("data",data=>{log+=data;const match=log.match(/http:\/\/localhost:\d+/);if(match)done(null,match[0]);});
      server.stderr.on("data",data=>{log+=data;});
      server.on("error",done);server.on("exit",code=>done(Error("静态服务器退出 "+code+"："+log)));
    });
    profile=await mkdtemp(path.join(tmpdir(),"neureader-chrome-"));
    chrome=spawn(chromeBin,[...((gpu||mode.device==="webgpu")&&process.env.NEUTTS_GPU_HEADED==="1"?[]:["--headless=new"]),"--remote-debugging-pipe","--user-data-dir="+profile,"--no-first-run","--no-default-browser-check","--disable-background-networking","--disable-sync","--disable-component-update","about:blank"],{stdio:["ignore","ignore","pipe","pipe","pipe"]});
    let chromeLog="";chrome.stderr.on("data",d=>{chromeLog=(chromeLog+d).slice(-8000);});
    channel=cdp(chrome,()=>chromeLog);
    const version=await channel.send("Browser.getVersion");
    console.log("Chrome:",version.product);
    const {targetId}=await channel.send("Target.createTarget",{url:"about:blank"});
    const {sessionId}=await channel.send("Target.attachToTarget",{targetId,flatten:true});
    const send=(method,params={})=>channel.send(method,params,sessionId);
    let pageErrors=[];
    channel.onEvent=m=>{if(m.sessionId===sessionId&&m.method==="Runtime.exceptionThrown")pageErrors.push(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text);};
    await send("Runtime.enable");await send("Page.enable");
    const nav=await send("Page.navigate",{url:base+"/chrome-smoke.html?device="+mode.device+(stream?"&stream=1":"")});if(nav.errorText)throw Error(nav.errorText);
    async function evaluate(expression,userGesture=false){
      const result=await send("Runtime.evaluate",{expression,awaitPromise:true,returnByValue:true,userGesture});
      if(result.exceptionDetails)throw Error(result.exceptionDetails.exception?.description||result.exceptionDetails.text);
      return result.result.value;
    }
    async function poll(expression,timeout,description){
      const end=Date.now()+timeout;let last;
      while(Date.now()<end){try{last=await evaluate(expression);if(last)return last;}catch(error){last=error.message;}await wait(250);}
      throw Error(description+" (last: "+String(last)+") "+pageErrors.slice(-2).join("; "));
    }
    await poll('document.getElementById("smoke-runtime")?.dataset.ready',25000,"Chrome 验收页加载超时");
    if(await evaluate('document.getElementById("smoke-runtime").dataset.ready')!=="true")throw Error("Chrome 无法读取运行组件 manifest");
    const {root:doc}=await send("DOM.getDocument");
    const {nodeId}=await send("DOM.querySelector",{nodeId:doc.nodeId,selector:"#smoke-files"});
    await send("DOM.setFileInputFiles",{nodeId,files});
    console.log("Chrome 正在验证并缓存授权模型…");
    const imported=await poll('(()=>{const el=document.getElementById("smoke-result");return ["ready","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent}:null})()',120000,"模型导入超时");
    if(imported.state!=="ready"||await evaluate('document.getElementById("smoke-run").disabled'))throw Error("模型导入未通过："+imported.message);
    if(speech){
      await evaluate('document.getElementById("smoke-speech").click();true');
      console.log("Chrome 正在执行官方中文前处理、双分支 WebGPU 事件及声学帧生成、预热解码…");
      let lastStatus="";
      const done=await poll('(function(){const el=document.getElementById("smoke-speech-result");return el?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',30000,"WebGPU 中文语音验收页未启动");
      if(!done)throw Error("中文语音测试未运行");
      const deadline=Date.now()+600000;
      let finished=done;
      while(!["pass","error"].includes(finished.state)&&Date.now()<deadline){
        if(finished.message!==lastStatus){console.log(finished.message);lastStatus=finished.message;}
        await wait(1000);finished=await evaluate('(function(){const el=document.getElementById("smoke-speech-result");return {state:el.dataset.state,message:el.textContent,report:el.dataset.report}})()');
      }
      if(finished.state!=="pass")throw Error(finished.state==="error"?finished.message:"WebGPU 中文端到端验收超时："+finished.message);
      const report=validateSpeechReport(JSON.parse(finished.report),frontendManifest.identity);
      const media=await poll('(()=>{const a=document.getElementById("smoke-speech-audio");return a.error?{error:a.error.message}:a.readyState>=1&&Number.isFinite(a.duration)?{duration:a.duration}:null})()',20000,"Chrome 解码中文 WAV 超时");
      if(media.error||Math.abs(media.duration-report.seconds)>.02)throw Error("Chrome 中文 WAV 解码失败或时长错误");
      const base64=await evaluate('(async()=>{const b=new Uint8Array(await (await fetch(document.getElementById("smoke-speech-wav").href)).arrayBuffer());let s="";for(let i=0;i<b.length;i+=8192)s+=String.fromCharCode(...b.subarray(i,i+8192));return btoa(s)})()');
      const wav=Buffer.from(base64,"base64");
      if(wav.length!==44+report.samples*2||wav.toString("ascii",0,4)!=="RIFF"||wav.toString("ascii",8,12)!=="WAVE"||wav.readUInt16LE(20)!==1||wav.readUInt16LE(22)!==1||wav.readUInt32LE(24)!==24000||wav.readUInt16LE(34)!==16||wav.readUInt32LE(40)!==report.samples*2||!wav.subarray(44).some(v=>v!==0))throw Error("中文 WebGPU WAV 不完整");
      const final={...report,chromeProduct:version.product,headless:process.env.NEUTTS_GPU_HEADED!=="1",chromeDecodedDuration:media.duration,wavBytes:wav.length,wavSHA256:createHash("sha256").update(wav).digest("hex")};
      await writeFile(path.join(out,"neutts-webgpu-zh.wav"),wav);await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");
      console.log(JSON.stringify({status:final.status,adapter:final.adapter,text:final.text,voice:final.voice,wordCount:final.wordCount,flowCount:final.flowCount,frameCount:final.frameCount,seconds:final.seconds,prefillMs:final.prefillMs,generationMs:final.generationMs,decoderMs:final.decoderMs,firstMs:final.firstMs,rtf:final.rtf,coldRTF:final.coldRTF,subjectiveListening:final.subjectiveListening},null,2));
      console.log("真实 NeuTTS WebGPU 中文端到端生成与数值验收通过（主观试听待确认）：",out);return;
    }
    if(prompt){
      await evaluate('document.getElementById("smoke-prompt").click();true');
      console.log("Chrome 正在运行官方中文前处理、真实音色条件和 GPU prefill…");
      const done=await poll('(()=>{const el=document.getElementById("smoke-prompt-result");return el&&["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',420000,"官方文本/音色条件 WebGPU 验收超时");
      if(done.state!=="pass")throw Error(done.message);
      const report=JSON.parse(done.report),check=(r,tol)=>r&&[r.maxError,r.maxRef,r.relativeL2].every(Number.isFinite)&&r.maxError>=0&&r.maxRef>=0&&r.relativeL2>=0&&r.maxError<=tol*(1+r.maxRef)&&r.relativeL2<=tol;
      const layers=[0,1,2,3,4,5,3,4,5,6,7,8];
      let position=0,split=false;
      const validChunks=Array.isArray(report.validation)&&report.validation.every(c=>{
        const phase=position<report.voiceLessTokens?"voice-less":"reference-voice";
        if(c.position!==position||![1,4,16].includes(c.tokens)||c.phase!==phase||!check(c.embedding,.002)||!check(c.projection,.002)||!check(c.eventLogits,.002)||c.layers?.length!==12||c.layers.some((v,i)=>v.block!==layers[i]||v.pass!==(i>=6&&i<=8?0:-1)||!check(v,.002)))return false;
        position+=c.tokens;if(position===report.voiceLessTokens)split=true;
        return phase!=="voice-less"||position<=report.voiceLessTokens;
      });
      if(report.status!=="pass"||report.kind!=="neutts-official-frontend-conditioned-prefill"||report.modelInference!==false||report.linguisticSpeech!==false||report.modelRevision!==MODEL_REVISION||report.frontendIdentity!==frontendManifest.identity||report.language!=="zh"||report.voice!=="mei"||report.text!==PROMPT_TEXT||report.wordCount!==9||report.normalized!=="qing1 chen2 de yang2 guang1 zhao4 jin4 shu1 fang2."||report.voiceFrames!==45||report.voiceStreamElements!==105||report.prefixTokens!==2||report.voiceLessTokens!==report.textTokens+3||report.conditionedTokens!==report.voiceLessTokens+report.referenceElements||report.prefillReferenceFrames!==44||report.lastEndIndex!==102||report.referenceElements!==103||report.voiceLessTokens!==87||report.conditionedTokens!==190||report.capacity!==PROMPT_CAPACITY||report.cacheBanks!==12||report.kvBytes!==12*PROMPT_CAPACITY*512*4||report.conditionedTokens>PROMPT_CAPACITY||report.auxiliary?.length!==2||report.auxiliary[0].voice!=="wei"||report.auxiliary[0].normalized!==report.normalized||report.auxiliary[1].voice!=="hao"||report.auxiliary[1].normalized===report.normalized||!split||position!==report.conditionedTokens||!validChunks||!check(report.guidance?.z,PROMPT_TOLERANCE)||!check(report.guidance?.logits,PROMPT_TOLERANCE)||!check(report.guidance?.referenceGap,PROMPT_TOLERANCE)||report.referenceGapClasses!==101||report.referenceGapSampled!==false||report.settings?.voiceGuidance!==.3||report.settings?.textGuidance!==1||report.intermediateReadbacksDuringGraph!==0||![report.prefillMs,report.cpuReferenceMs,report.frontendMs].every(x=>Number.isFinite(x)&&x>0))throw Error("官方 prompt / 声音条件报告校验失败");
      const final={...report,chromeProduct:version.product,headless:process.env.NEUTTS_GPU_HEADED!=="1"};await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");
      console.log(JSON.stringify({status:report.status,adapter:report.adapter,text:report.text,voice:report.voice,normalized:report.normalized,wordCount:report.wordCount,conditionedTokens:report.conditionedTokens,voiceLessTokens:report.voiceLessTokens,prefillReferenceFrames:report.prefillReferenceFrames,prefillMs:report.prefillMs,guidance:report.guidance},null,2));console.log("真实 NeuTTS 官方中文与音色条件 WebGPU prefill 验收通过（未生成中文语音）：",out);return;
    }
    if(decoder){
      await evaluate('document.getElementById("smoke-decoder").click();true');
      console.log("Chrome 正在将真实 GPU Flow 潜变量通过 MiniDec 解码为 PCM…");
      const done=await poll('(()=>{const el=document.getElementById("smoke-decoder-result");return el&&["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',360000,"WebGPU PCM 解码验收超时");
      if(done.state!=="pass")throw Error(done.message);
      const report=JSON.parse(done.report),tol=DECODER_TOLERANCE;
      const names=["frames","input","upsample","tf0","tf1","transformer","conv0","stage0","stage1","stage2","stage3","pcm"];
      const finite=r=>r&&[r.maxError,r.maxRef,r.relativeL2].every(Number.isFinite)&&r.maxError>=0&&r.maxRef>=0&&r.relativeL2>=0&&r.maxError<=tol*(1+r.maxRef)&&r.relativeL2<=tol;
      const timed=a=>Array.isArray(a)&&a.length===3&&a.every(v=>Number.isFinite(v)&&v>0);
      if(report.status!=="pass"||report.kind!=="neutts-controlled-webgpu-pcm"||report.modelInference!==false||report.linguisticSpeech!==false||report.modelRevision!==MODEL_REVISION||report.source!=="actual-gpu-flow-latents-with-controlled-prefix-and-noise"||report.generatedFrames!==DECODER_FRAMES||report.latentWidth!==96||report.flowSteps!==4||report.frameSamples!==1920||report.postCalibration!=="affH"||report.decoderLayers!==2||JSON.stringify(report.upsampleRatios)!=="[8,6,5,4]"||report.sampleRate!==24000||report.samples!==DECODER_FRAMES*1920||report.seconds!==report.samples/24000||!Number.isFinite(report.rms)||report.rms<1e-7||!Number.isFinite(report.peak)||report.peak>1.000001||report.intermediateReadbacksDuringGraph!==0||report.validation?.length!==names.length||report.validation.some((r,i)=>r.name!==names[i]||!finite(r))||!timed(report.trials)||!timed(report.generationTrials)||!Number.isFinite(report.medianMs)||report.medianMs<=0||!Number.isFinite(report.decoderRTF)||report.decoderRTF<=0)throw Error("WebGPU 解码数值或报告不完整");
      const media=await poll('(()=>{const a=document.getElementById("smoke-decoder-audio");return a.error?{error:a.error.message}:a.readyState>=1&&Number.isFinite(a.duration)?{duration:a.duration}:null})()',20000,"Chrome 解码 WAV 超时");
      if(media.error||Math.abs(media.duration-report.seconds)>.02)throw Error("Chrome WAV 解码失败或时长错误");
      const base64=await evaluate('(async()=>{const b=new Uint8Array(await (await fetch(document.getElementById("smoke-decoder-wav").href)).arrayBuffer());let s="";for(let i=0;i<b.length;i+=8192)s+=String.fromCharCode(...b.subarray(i,i+8192));return btoa(s)})()');
      const wav=Buffer.from(base64,"base64");
      if(wav.length!==44+report.samples*2||wav.toString("ascii",0,4)!=="RIFF"||wav.toString("ascii",8,12)!=="WAVE"||wav.readUInt16LE(20)!==1||wav.readUInt16LE(22)!==1||wav.readUInt32LE(24)!==24000||wav.readUInt16LE(34)!==16||wav.readUInt32LE(40)!==report.samples*2)throw Error("WebGPU WAV 文件格式校验失败");
      if(!wav.subarray(44).some(v=>v!==0))throw Error("WebGPU WAV 无有效音频样本");
      const final={...report,chromeProduct:version.product,headless:process.env.NEUTTS_GPU_HEADED!=="1",chromeDecodedDuration:media.duration,wavBytes:wav.length,wavSHA256:createHash("sha256").update(wav).digest("hex")};
      await writeFile(path.join(out,"neutts-controlled-webgpu.wav"),wav);await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");
      console.log(JSON.stringify(final,null,2));console.log("真实 NeuTTS WebGPU 受控声学帧 PCM 验收通过（非中文语音）：",out);return;
    }
    if(flow){
      await evaluate('document.getElementById("smoke-flow").click();true',true);
      console.log("Chrome 正在验证真实 NeuTTS Flow Head 声学潜变量生成及反馈…");
      const done=await poll('(()=>{const el=document.getElementById("smoke-flow-result");return el&&["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',240000,"WebGPU Flow Head 验收超时");
      if(done.state!=="pass")throw Error(done.message);
      const report=JSON.parse(done.report),tol=0.002,finite=r=>r&&[r.maxError,r.maxRef,r.relativeL2].every(Number.isFinite)&&r.maxError<=tol*(1+r.maxRef)&&r.relativeL2<=tol;
      function chunk(c,pos,n){return c?.position===pos&&c.tokens===n&&finite(c.embedding)&&finite(c.projection)&&finite(c.eventLogits)&&c.layers?.length===12&&c.layers.every(finite);}
      if(report.status!=="pass"||report.kind!=="neutts-flow-controlled-latent-feedback"||report.modelInference!==false||report.modelRevision!==MODEL_REVISION||report.flowSteps!==4||report.headDepth!==4||report.latentWidth!==96||report.conditionalWidth!==128||report.generatedFrames!==3||report.feedbackKind!=="gpu-latent-readback-to-js-then-append"||report.intermediateReadbacksDuringFlow!==0||!chunk(report.prefill,0,4)||report.feedback?.length!==3||report.feedback.some((f,i)=>f.position!==4+i||!finite(f.flow?.latent)||f.flow.steps?.length!==4||f.flow.steps.some(s=>!finite(s.velocity)||!finite(s.frame))||!chunk(f.appended,4+i,1))||report.flowTrials?.length!==9||![report.medianFlowMs,...report.flowTrials].every(x=>Number.isFinite(x)&&x>0))throw Error("声学潜变量生成报告校验不完整");
      const final={...report,chromeProduct:version.product,headless:process.env.NEUTTS_GPU_HEADED!=="1"};await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");
      console.log(JSON.stringify({status:final.status,adapter:final.adapter,generatedFrames:final.generatedFrames,flowSteps:final.flowSteps,latentWidth:final.latentWidth,medianFlowMs:final.medianFlowMs,feedbackKind:final.feedbackKind},null,2));console.log("真实 NeuTTS WebGPU Flow Head 潜变量生成反馈验收通过（未解码音频）：",out);return;
    }
    if(incremental){
      await evaluate('document.getElementById("smoke-incremental").click();true',true);
      console.log("Chrome 正在验证 NeuTTS 真权重 F16 KV prefill、增量和事件 logits…");
      const done=await poll('(()=>{const el=document.getElementById("smoke-incremental-result");return el&&["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',240000,"WebGPU KV 及事件头验收超时");
      if(done.state!=="pass")throw Error(done.message);
      const report=JSON.parse(done.report),tol=0.002,finite=r=>r&&[r.maxError,r.maxRef,r.limit,r.relativeL2].every(Number.isFinite)&&r.maxError<=tol*(1+r.maxRef)&&r.relativeL2<=tol;
      const expected=[0,1,2,3,4,5,3,4,5,6,7,8];
      function validChunks(chunks,prefill){
        if(!Array.isArray(chunks)||chunks.length!==(prefill?9:12))return false;
        let pos=0;for(let i=0;i<chunks.length;i++){const c=chunks[i],n=i===0&&prefill?4:1;if(c.position!==pos||c.tokens!==n||!finite(c.embedding)||!finite(c.projection)||!finite(c.eventLogits)||c.layers?.length!==12||c.layers.some((r,j)=>r.block!==expected[j]||r.pass!==(j>=6&&j<=8?0:-1)||!finite(r)))return false;pos+=n;}return pos===12;
      }
      if(report.status!=="pass"||report.kind!=="neutts-incremental-f16-kv"||report.modelInference!==false||report.modelRevision!==MODEL_REVISION||report.physicalLayers!==9||report.scheduledLayers!==12||report.cacheBanks!==12||report.capacity!==64||report.kvBytes!==12*64*512*4||report.prefillTokens!==4||report.streamTokens!==12||report.eventClasses!==111||report.latentWidth!==96||report.cachePrecision!=="packed-f16-kv-f32-q"||report.intermediateReadbacksDuringGraph!==0||!validChunks(report.validation?.mixed,true)||!validChunks(report.validation?.reset,true)||!validChunks(report.validation?.sequential,false)||report.prefillTrials?.length!==3||report.stepTrials?.length!==24||![report.medianPrefillMs,report.medianStepMs,...report.prefillTrials,...report.stepTrials].every(x=>Number.isFinite(x)&&x>0))throw Error("增量 KV 报告校验不完整");
      const final={...report,chromeProduct:version.product,headless:process.env.NEUTTS_GPU_HEADED!=="1"};await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");
      console.log(JSON.stringify({status:final.status,adapter:final.adapter,scheduledLayers:final.scheduledLayers,cacheBanks:final.cacheBanks,capacity:final.capacity,prefillTokens:final.prefillTokens,streamTokens:final.streamTokens,medianPrefillMs:final.medianPrefillMs,medianStepMs:final.medianStepMs,kvBytes:final.kvBytes,eventClasses:final.eventClasses},null,2));console.log("真实 NeuTTS WebGPU 增量 KV 与事件头验收通过（不含自由语音生成）：",out);return;
    }
    if(backbone){
      await evaluate('document.getElementById("smoke-backbone").click();true',true);
      console.log("Chrome 正在执行 12 次真实 NeuTTS 主干 Transformer 前向计算…");
      const done=await poll('(()=>{const el=document.getElementById("smoke-backbone-result");return el&&["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',240000,"WebGPU 主干前向验收超时");
      if(done.state!=="pass")throw Error(done.message);
      const report=JSON.parse(done.report),finite=r=>r&&[r.maxError,r.limit,r.relativeL2].every(Number.isFinite)&&r.maxError<=r.limit&&r.relativeL2<=5e-4;
      const expected=[0,1,2,3,4,5,3,4,5,6,7,8];
      if(report.status!=="pass"||report.kind!=="neutts-backbone-full-prefix"||report.modelInference!==false||report.modelRevision!==MODEL_REVISION||report.physicalLayers!==9||report.scheduledLayers!==12||report.tokens!==8||report.intermediateReadbacksDuringGraph!==0||report.checkpoints.length!==12||report.checkpoints.some((r,i)=>r.block!==expected[i]||r.pass!==(i>=6&&i<=8?0:-1)||!finite(r))||!finite(report.projection)||![report.medianMs,report.medianReadbackMs].every(Number.isFinite))throw Error("主干 GPU 报告校验不完整");
      const final={...report,chromeProduct:version.product,headless:process.env.NEUTTS_GPU_HEADED!=="1"};await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");console.log(JSON.stringify(final,null,2));console.log("真实 NeuTTS 全主干 WebGPU 前向验收通过（不含语音生成）：",out);return;
    }
    if(gpu){
      await evaluate('document.getElementById("smoke-gpu").click();true',true);
      console.log("Chrome 正在使用真实 NeuTTS Q8_0 权重执行 WebGPU 算子…");
      const done=await poll('(()=>{const el=document.getElementById("smoke-gpu-result");return el&&["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',180000,"WebGPU 权重算子验收超时");
      if(done.state!=="pass")throw Error(done.message);
      const report=JSON.parse(done.report);
      if(report.kind!=="neutts-real-q8-operators"||report.modelInference!==false||report.modelRevision!==MODEL_REVISION||report.results.length!==MODEL_Q8_TARGETS.length||MODEL_Q8_TARGETS.some(t=>!report.results.some(r=>r.file===t.file&&r.tensor===t.name))||report.results.some(r=>![r.maxError,r.limit,r.relativeL2,r.medianMs,r.medianReadbackMs].every(Number.isFinite)||r.maxError>r.limit||r.relativeL2>1e-4))throw Error("真实权重 WebGPU 报告未通过数值校验");
      const final={...report,chromeProduct:version.product,headless:process.env.NEUTTS_GPU_HEADED!=="1"};await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");console.log(JSON.stringify(final,null,2));console.log("真实 NeuTTS Q8_0 权重 WebGPU 算子验收通过（不是完整模型推理）：",out);return;
    }
    if(reader){
      const waitReader=()=>poll('(()=>{const el=document.getElementById("smoke-reader-result");return el&&["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',380000,"连续朗读/缓存验收超时");
      await evaluate('document.getElementById("smoke-reader").click();true',true);
      console.log("Chrome 正在真实合成并播放四段中文，验证独立符号跳过、自然停顿、预取与暂停…");
      const cold=await waitReader();if(cold.state!=="pass")throw Error("连续朗读失败："+cold.message);
      const playback=JSON.parse(cold.report);
      if(playback.device!==mode.device||playback.actualSyntheses!==4||playback.segments.length!==4||playback.skippedSymbols?.length!==6||!playback.pauseCheck?.passed||!playback.gapPauseCheck?.passed||playback.pauseProfile!=="natural"||playback.plannedPauseTotalMs!==2730||![["sentence",380],["paragraph",850],["chapter",1500]].every(([kind,ms],i)=>{const row=playback.segments[i+1];return row.pauseKind===kind&&row.plannedPauseMs===ms&&Number.isFinite(row.transitionGapMs)&&row.transitionGapMs>=ms-30&&Number.isFinite(row.unplannedGapMs)&&row.unplannedGapMs>=0;})||(mode.device==="webgpu"&&(playback.workersCreated!==1||playback.segments.some(s=>s.backend!=="webgpu"||!s.fragments?.length||s.fragments.some(f=>!f.eos))||new Set(playback.segments.map(s=>s.requestIndex)).size!==4)))throw Error("冷缓存真实朗读报告不完整");
      // Reload the exact origin, preserve IndexedDB, do not re-import files.
      const timeOrigin=await evaluate("performance.timeOrigin");await send("Page.reload",{ignoreCache:false});
      await poll('performance.timeOrigin!=='+JSON.stringify(timeOrigin)+'&&document.getElementById("smoke-model")?.dataset.ready==="true"&&document.getElementById("smoke-runtime")?.dataset.ready==="true"&&!document.getElementById("smoke-warm").disabled',30000,"刷新后模型缓存或运行组件不可用");
      await evaluate('document.getElementById("smoke-warm").click();true',true);
      const warm=await waitReader();if(warm.state!=="pass")throw Error("刷新后缓存验证失败："+warm.message);
      const cache=JSON.parse(warm.report);
      if(cache.device!==mode.device||cache.workerCreated||cache.items.length!==4||cache.items.some(item=>!item.cacheHit||(mode.device==="webgpu"&&item.backend!=="webgpu")))throw Error("刷新后缓存报告不完整");
      const final={status:"pass",suite:"continuous-reader",device:mode.device,threads:mode.threads,modelRevision:MODEL_REVISION,runtimeVersion:RUNTIME_VERSION,runtimeIdentity:manifest.identity,chromeProduct:version.product,playback,cache,subjectiveListening:"not tested"};
      await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");console.log(JSON.stringify(final,null,2));console.log("真实 Chrome 连续朗读与缓存验收通过：",out);return;
    }
    await evaluate('document.getElementById("smoke-text").value='+JSON.stringify(testCase.text)+';document.getElementById("smoke-voice").value='+JSON.stringify(testCase.voice)+';true');
    await evaluate('document.getElementById("smoke-run").click(); true');
    console.log("Chrome 已启动真实中文 NeuTTS Worker，等待音频…");
    const result=await poll('(()=>{const el=document.getElementById("smoke-result");return ["pass","error"].includes(el.dataset.state)?{state:el.dataset.state,message:el.textContent,report:el.dataset.report}:null})()',380000,"真实中文推理超时");
    if(result.state!=="pass")throw Error("真实中文推理失败："+result.message);
    const report=JSON.parse(result.report);
    if(report.backend!==(mode.device==="webgpu"?"webgpu":"wasm")||(mode.device==="webgpu"&&(report.readerVersion!==GPU_READER_VERSION||report.adapter?.isFallbackAdapter!==false||!report.fragments?.length||report.fragments.some(f=>!f.eos)))||report.language!=="zh"||report.runtimeVersion!==RUNTIME_VERSION||report.runtimeIdentity!==manifest.identity||report.device!==mode.device||report.threads!==mode.threads||report.voice!==testCase.voice||report.text!==testCase.text||!report.samples||(stream&&(!report.stream||report.stream.samples!==report.samples||report.stream.chunks<1)))throw Error("Chrome 验收报告不完整");
    // The media element must accept the real generated WAV, not just a text report.
    const media=await poll('(()=>{const a=document.getElementById("smoke-audio");return a.error?{error:a.error.message}:a.readyState>=1&&Number.isFinite(a.duration)?{duration:a.duration}:null})()',20000,"Chrome WAV 解码超时");
    if(media.error||Math.abs(media.duration-report.seconds)>.05)throw Error("Chrome WAV 解码失败或时长错误");
    const base64=await evaluate('(async()=>{const b=new Uint8Array(await (await fetch(document.getElementById("smoke-wav").href)).arrayBuffer());let s="";for(let i=0;i<b.length;i+=8192)s+=String.fromCharCode(...b.subarray(i,i+8192));return btoa(s)})()');
    const wav=Buffer.from(base64,"base64");
    if(wav.toString("ascii",0,4)!=="RIFF"||wav.toString("ascii",8,12)!=="WAVE"||wav.readUInt16LE(22)!==1||wav.readUInt32LE(24)!==24000||wav.readUInt32LE(40)!==report.samples*2||wav.length!==44+report.samples*2)throw Error("WAV 文件格式校验失败");
    const final={status:"pass",caseId:testCase.id,review:testCase.review,...report,chromeProduct:version.product,chromeDecodedDuration:media.duration,wavBytes:wav.length,wavSHA256:createHash("sha256").update(wav).digest("hex"),subjectiveListening:"not tested"};
    await writeFile(path.join(out,"neutts-chrome-zh.wav"),wav);
    await writeFile(path.join(out,"report.json"),JSON.stringify(final,null,2)+"\n");
    console.log(JSON.stringify(final,null,2));
    console.log("真实 Chrome 验收通过。音频与报告：",out);
  }finally{
    channel?.close();
    if(chrome&&!chrome.killed)chrome.kill();
    if(server&&!server.killed)server.kill();
    if(profile){await wait(300);await rm(profile,{recursive:true,force:true,maxRetries:4,retryDelay:100}).catch(()=>{});}
  }
}
function cdp(child,getLog){
  let nextId=0,buffer=Buffer.alloc(0),closed=false;
  const pending=new Map(),api={onEvent:()=>{}};
  function fail(error){if(closed)return;closed=true;for(const job of pending.values()){clearTimeout(job.timer);job.reject(error);}pending.clear();}
  child.on("error",fail);
  child.on("exit",(code,signal)=>fail(Error("Chrome 退出 "+(code??signal)+"："+getLog())));
  child.stdio[3].on("error",fail);child.stdio[4].on("error",fail);
  child.stdio[4].on("data",chunk=>{
    buffer=Buffer.concat([buffer,chunk]);let end;
    while((end=buffer.indexOf(0))>=0){
      const raw=buffer.subarray(0,end).toString("utf8");buffer=buffer.subarray(end+1);
      if(!raw)continue;let msg;try{msg=JSON.parse(raw);}catch{fail(Error("Chrome CDP 管道消息异常"));return;}
      if(msg.id){const job=pending.get(msg.id);if(!job)continue;pending.delete(msg.id);clearTimeout(job.timer);if(msg.error)job.reject(Error(msg.error.message));else job.resolve(msg.result);}
      else api.onEvent(msg);
    }
  });
  api.send=(method,params={},sessionId)=>new Promise((resolve,reject)=>{
    if(closed)return reject(Error("Chrome CDP 已关闭"));
    const id=++nextId,timer=setTimeout(()=>{pending.delete(id);reject(Error("CDP 超时: "+method));},30000);
    pending.set(id,{resolve,reject,timer});child.stdio[3].write(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})})+"\0");
  });
  api.close=()=>fail(Error("Chrome 验收结束"));
  return api;
}
try{await main();}
catch(error){
  const report={status:"failed",suite:speech?"webgpu-speech":prompt?"webgpu-prompt":decoder?"webgpu-decoder":flow?"webgpu-flow":incremental?"webgpu-incremental":backbone?"webgpu-backbone":gpu?"webgpu-real-weights":reader?"continuous-reader":"single-sample",device:mode.device,threads:mode.threads,caseId:testCase.id,testedAt:new Date().toISOString(),error:error.message};
  await writeFile(path.join(out,"report.json"),JSON.stringify(report,null,2)+"\n");
  console.error("Chrome 验收未通过:",error.message);process.exitCode=1;
}
