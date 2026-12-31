// Controlled Mini 1 stream: actual token/BOS/event embeddings, input projection
// and event logits. Audio frame inputs are deterministic synthetic latents;
// not a sentence, official voice conditioning, random sampling or decoded PCM.
import {inspectGGUF,extractF32Tensor} from "./gguf-inspect.js";
import {loadBackbone,backboneCPU,projectF32,compareBackbone} from "./backbone-reference.js";
import {roundHalf} from "./half.js";
export const KV_CAPACITY=64,KV_TOLERANCE=0.002,PREFILL_TOKENS=4;
export function loadIncrementalModel(bytes){
  const backbone=loadBackbone(bytes),{tensors,metadata}=inspectGGUF(bytes,{metadataKeys:["minitts.xdim","minitts.ids.ev0"]});
  const {d,zdim,table}=backbone,xdim=metadata["minitts.xdim"],eventBase=metadata["minitts.ids.ev0"],events=111;
  if(xdim!==96||!Number.isInteger(eventBase)||eventBase<1||eventBase+events>table)throw Error("Mini 1 事件/声学帧配置不匹配");
  function f32(name,dims){const t=tensors.find(t=>t.name===name);if(!t||t.type!==0||t.dimensions.length!==dims.length||t.dimensions.some((v,i)=>v!==dims[i]))throw Error("不匹配生成器权重："+name);return extractF32Tensor(bytes,t);}
  return {...backbone,xdim,eventBase,events,embeddings:f32("emb.weight",[d,table]),bos:f32("bos",[d]),inp:f32("inp.weight",[xdim,d]),eventW:f32("ev.weight",[zdim,events]),eventB:f32("ev.bias",[events])};
}
export function controlledStream(model,alternate=false){
  const makeFrame=(seed)=>Float32Array.from({length:model.xdim},(_,i)=>Math.sin((i+1)*.17+seed)*.25+Math.cos(i*.031-seed)*.1);
  // Prefix has actual token rows + actual BOS vector. Then teacher-forced event/frame inputs.
  // The two streams use distinct tokens and frames, to detect state leakage after reset.
  const offset=alternate?10:0;
  return [{kind:"token",id:1+offset},{kind:"token",id:2+offset},{kind:"token",id:3+offset},{kind:"bos"},
    {kind:"event",id:alternate?12:5},{kind:"frame",values:makeFrame(offset+1)},
    {kind:"event",id:alternate?22:8},{kind:"frame",values:makeFrame(offset+2)},
    {kind:"frame",values:makeFrame(offset+3)},{kind:"event",id:alternate?32:10},
    {kind:"frame",values:makeFrame(offset+4)},{kind:"frame",values:makeFrame(offset+5)}];
}
export function validateElement(model,element){
  if(!element||!["token","event","bos","frame"].includes(element.kind))throw Error("无效主干输入元素");
  if(element.kind==="token"&&(!Number.isInteger(element.id)||element.id<0||element.id>=model.table||(element.id>=model.eventBase&&element.id<model.eventBase+model.events)))throw Error("token 超出范围");
  if(element.kind==="event"&&(!Number.isInteger(element.id)||element.id<0||element.id>=model.events))throw Error("事件 ID 超出范围");
  if(element.kind==="frame"&&(!(element.values instanceof Float32Array)||element.values.length!==model.xdim||!element.values.every(v=>Number.isFinite(v)&&Math.abs(v)<=65504)))throw Error("无效 96 维声学帧");
}
export function encodeElements(model,elements){
  const n=elements.length,ids=new Uint32Array(n),kinds=new Uint32Array(n),frames=new Float32Array(n*model.xdim);
  for(let i=0;i<n;i++){const e=elements[i];validateElement(model,e);
    ids[i]=e.kind==="token"?e.id:e.kind==="event"?model.eventBase+e.id:0;
    kinds[i]=e.kind==="bos"?1:e.kind==="frame"?2:0;
    if(e.kind==="frame")frames.set(e.values.map(roundHalf),i*model.xdim);
  }
  return {ids,kinds,frames};
}
export function inputEmbeddings(model,elements){
  const {ids,kinds,frames}=encodeElements(model,elements),{d,xdim,embeddings,bos,inp}=model,x=new Float32Array(elements.length*d);
  for(let i=0;i<elements.length;i++){
    x.set(embeddings.subarray(ids[i]*d,(ids[i]+1)*d),i*d);
    if(kinds[i]===1)for(let j=0;j<d;j++)x[i*d+j]+=bos[j];
    if(kinds[i]===2){const a=projectF32(inp,frames.subarray(i*xdim,(i+1)*xdim),xdim,d);for(let j=0;j<d;j++)x[i*d+j]+=a[j];}
  }
  return x;
}
export function eventLogits(model,z){
  const result=projectF32(model.eventW,z,model.zdim,model.events);return result.map((v,i)=>v+model.eventB[i%model.events]);
}
export function referenceStream(model,elements){
  const x=inputEmbeddings(model,elements),ref=backboneCPU(model,x,{halfKV:true});return {...ref,x,logits:eventLogits(model,ref.z)};
}
export function compareChunk(model,chunk,ref,position,n){
  const check=(data,all,width)=>compareBackbone(data,all.subarray(position*width,(position+n)*width),KV_TOLERANCE);
  return {position,tokens:n,embedding:check(chunk.x,ref.x,model.d),layers:chunk.layers.map((x,i)=>({...model.schedule[i],...check(x,ref.checkpoints[i],model.d)})),projection:check(chunk.z,ref.z,model.zdim),eventLogits:check(chunk.logits,ref.logits,model.events)};
}
