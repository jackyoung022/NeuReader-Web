// Browser and local Node share the pinned official frontend ABI. No speech
// synthesis is invoked here, and no prompt/voice data leaves the device.
import {MODEL_REVISION,RUNTIME_VERSION,VOICES,readModel,MODEL_ASSETS} from "./model.js";
import {BACKBONE_FILE} from "./backbone-reference.js";
import {isSpeakableText} from "./reading.js";
export const FRONTEND_FILES=["frontend.data","frontend.mjs","frontend.wasm"],FRONTEND_VERSION="2.0.1-frontend-v1";
export function validateFrontendManifest(m){
  if(!m||m.runtimeVersion!==RUNTIME_VERSION||m.modelRevision!==MODEL_REVISION||m.variant!=="frontend"||m.frontendVersion!==FRONTEND_VERSION||m.backend!=="wasm"||m.maxThreads!==1||!(/^[a-f0-9]{64}$/).test(m.identity)||JSON.stringify(m.files)!==JSON.stringify(FRONTEND_FILES))throw Error("独立官方前处理组件版本不匹配");
  return m;
}
export function bindFrontend(module,backboneBytes){
  if(module.ccall("nf_version","string",[],[])!==FRONTEND_VERSION)throw Error("前处理 ABI 不匹配");
  if(!(backboneBytes instanceof Uint8Array)||backboneBytes.length!==MODEL_ASSETS[BACKBONE_FILE].size)throw Error("前处理模型权重大小错误");
  module.FS.mkdir("/models");module.FS.writeFile("/models/"+BACKBONE_FILE,backboneBytes);
  let voices;
  try{voices=JSON.parse(module.FS.readFile("/voices/voices.json",{encoding:"utf8"}));}catch{throw Error("官方声音资源无效");}
  if(module.ccall("nf_open","number",[],[])!==0)throw Error(module.ccall("nf_error","string",[],[])||"官方前处理初始化失败");
  let closed=false;
  function prepare(text,language,voice){
    if(closed)throw Error("前处理组件已关闭");
    if(typeof text!=="string"||text.length>300||text.includes("\0")||!isSpeakableText(text)||!Object.hasOwn(VOICES,language)||!VOICES[language].includes(voice))throw Error("无效文本或官方音色");
    const meta=voices[voice];if(!meta||meta.language!==language||typeof meta.transcript!=="string")throw Error("官方参考文本无效");
    let prompt,reference,settings;const units=[];
    module.onNeuPrompt=p=>{prompt=p;};module.onNeuUnit=(text,spoken)=>units.push({text,spoken});module.onNeuVoice=v=>{reference=v;};module.onNeuSettings=s=>{settings=s;};
    try{
      if(module.ccall("nf_prepare","number",["string","string","string","string"],[text,language,voice,meta.transcript])!==0)throw Error(module.ccall("nf_error","string",[],[])||"官方前处理失败");
    }finally{module.onNeuPrompt=module.onNeuUnit=module.onNeuVoice=module.onNeuSettings=null;}
    return validatePrepared({text,language,voice,prompt,reference,settings,units});
  }
  return {prepare,close(){if(closed)return;closed=true;module.ccall("nf_close",null,[],[]);module.FS.unlink("/models/"+BACKBONE_FILE);}};
}
export function validatePrepared(a){
  const {prompt:p,reference:r,settings:s,units}=a;
  const int=(v,lo,hi)=>Number.isInteger(v)&&v>=lo&&v<=hi;
  if(!p||!r||!s||!Array.isArray(units)||typeof p.normalized!=="string"||!p.normalized||typeof p.voiceNormalized!=="string"||!p.voiceNormalized||!(p.prefix instanceof Int32Array)||p.prefix.length!==2||!(p.text instanceof Int32Array)||!int(p.text.length,2,1024)||!int(p.voiceText,1,p.text.length-1)||!int(p.wordCount,1,300)||units.filter(u=>u.spoken).length!==p.wordCount||units.some(u=>typeof u.text!=="string"||typeof u.spoken!=="boolean")||!int(p.maxFrames,1,375)||!Number.isFinite(p.typicalFrames)||p.typicalFrames<=0)throw Error("前处理 Prompt 不完整");
  if(!(r.stream instanceof Int32Array)||!int(r.stream.length,1,1024)||!int(r.frames,1,128)||r.width!==96||!(r.x instanceof Float32Array)||r.x.length!==r.frames*96||!(r.y instanceof Float32Array)||r.y.length!==r.frames*512||!r.x.every(Number.isFinite)||!r.y.every(Number.isFinite)||r.stream.filter(v=>v===-1).length!==r.frames||r.stream.some(v=>v!==-1&&!int(v,2,110)))throw Error("官方音色声学帧无效");
  if(!Number.isFinite(s.temperature)||s.temperature<=0||!Number.isFinite(s.eventTemperature)||s.eventTemperature<=0||!Number.isFinite(s.textGuidance)||!Number.isFinite(s.voiceGuidance)||typeof s.refGap!=="boolean"||!int(s.durationFloor,0,100)||s.flowSteps!==4||s.maxFrameCap!==375||p.maxFrames>s.maxFrameCap)throw Error("官方生成设置无效");
  return a;
}
export async function loadBrowserFrontend(backboneBytes,signal){
  const root=new URL("../neutts-frontend/",import.meta.url);signal?.throwIfAborted();
  const res=await fetch(new URL("manifest.json",root),{signal});
  if(!res.ok)throw Error("缺少官方前处理组件，请运行 npm run frontend:build");
  const manifest=validateFrontendManifest(await res.json());
  const {default:createModule}=await import(new URL("frontend.mjs",root).href);
  signal?.throwIfAborted();
  const module=await createModule({locateFile:name=>new URL(name,root).href,print:()=>{},printErr:()=>{}});
  signal?.throwIfAborted();
  const bridge=bindFrontend(module,backboneBytes??await readModel(BACKBONE_FILE));
  return {...bridge,identity:manifest.identity};
}
