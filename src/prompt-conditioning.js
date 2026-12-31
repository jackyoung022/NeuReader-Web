// Follow the official Generator::run prefill up to the final reference END.
// This is not the later ref-gap sampling/reconstruction or target generation.
import {validatePrepared} from "./frontend-bridge.js";
import {validateElement,eventLogits} from "./incremental-reference.js";
import {compareBackbone} from "./backbone-reference.js";
export const PROMPT_TEXT="清晨的阳光照进书房。",PROMPT_VOICE="mei",PROMPT_CAPACITY=256,PROMPT_TOLERANCE=.003;
export function buildPromptBranches(model,prepared,{capacity=PROMPT_CAPACITY}={}){
  const {prompt,reference,settings}=validatePrepared(prepared);
  if(settings.textGuidance!==1||settings.voiceGuidance<=0||!settings.refGap)throw Error("当前验收仅支持固定 NeuTTS 的双分支、参考间隔设置");
  const token=id=>({kind:"token",id}),head=[...Array.from(prompt.prefix,token),...Array.from(prompt.text,token),{kind:"bos"}];
  let lastEnd=-1;
  for(let i=0;i<reference.stream.length;i++)if(reference.stream[i]>=6&&reference.stream[i]<10)lastEnd=i;
  if(lastEnd<0)throw Error("官方音色未包含 END 事件");
  const suffix=[];let frame=0;
  for(let i=0;i<=lastEnd;i++){
    const c=reference.stream[i];
    if(c===-1){suffix.push({kind:"frame",values:reference.x.slice(frame*model.xdim,(frame+1)*model.xdim)});frame++;}
    else suffix.push({kind:"event",id:c});
  }
  const conditioned=[...head,...suffix];
  for(const e of conditioned)validateElement(model,e);
  if(!frame||conditioned.length>capacity)throw Error("真实 prompt 超过实验 KV 容量");
  // Voice-less branch is exactly the head_c before reference events/frames.
  // The causal prefix has identical history, but separate cache is required
  // once both branches append output tokens during actual generation.
  return {conditioned,voiceLess:head,referenceElements:suffix.length,referenceFrames:frame,lastEndIndex:lastEnd,endSlot:reference.stream[lastEnd]-6,settings};
}
export function guidance(zc,zv,scale){
  if(!(zc instanceof Float32Array)||!(zv instanceof Float32Array)||zc.length!==zv.length||!zc.length||!Number.isFinite(scale)||!zc.every(Number.isFinite)||!zv.every(Number.isFinite))throw Error("CFG 输入无效");
  return zc.map((v,i)=>v+scale*(v-zv[i]));
}
export function gapProbabilities(logits,eventTemperature){
  // Official draw_gap uses all 101 durations, including DUR0 (zero gap).
  if(logits.length!==111||!logits.every(Number.isFinite)||!(eventTemperature>0))throw Error("参考间隔事件 logits 无效");
  const vals=Array.from(logits.subarray(10),v=>v/Math.max(eventTemperature,1e-4)),max=Math.max(...vals),exp=vals.map(v=>Math.exp(v-max)),sum=exp.reduce((a,b)=>a+b,0);
  return Float32Array.from(exp,v=>v/sum);
}
export function guidanceStats(model,c,v,settings){
  const z=guidance(c.z,v.z,settings.voiceGuidance);
  // Affine event head commutes with CFG; computed from actual branch logits.
  const logits=guidance(c.logits,v.logits,settings.voiceGuidance);
  const byZ=eventLogits(model,z);
  compareBackbone(logits,byZ,PROMPT_TOLERANCE);
  const gap=gapProbabilities(logits,settings.eventTemperature);
  return {z,logits,gap};
}
export function compareGuidance(a,b){
  const check=(x,y)=>compareBackbone(x,y,PROMPT_TOLERANCE);
  return {z:check(a.z,b.z),logits:check(a.logits,b.logits),referenceGap:check(a.gap,b.gap)};
}
export function summarizePrepared(p,branches){
  return {language:p.language,voice:p.voice,text:p.text,normalized:p.prompt.normalized,wordCount:p.prompt.wordCount,unitCount:p.units.length,prefixTokens:p.prompt.prefix.length,textTokens:p.prompt.text.length,voiceTextTokens:p.prompt.voiceText,targetTokens:p.prompt.text.length-p.prompt.voiceText,voiceFrames:p.reference.frames,voiceStreamElements:p.reference.stream.length,prefillReferenceFrames:branches.referenceFrames,referenceElements:branches.referenceElements,lastEndIndex:branches.lastEndIndex,endSlot:branches.endSlot,voiceLessTokens:branches.voiceLess.length,conditionedTokens:branches.conditioned.length,maxFrames:p.prompt.maxFrames,typicalFrames:p.prompt.typicalFrames,settings:p.settings};
}
