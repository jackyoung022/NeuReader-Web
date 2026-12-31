// NeuTTS Mini 1 timed event grammar and reference-gap plan, ported from
// pinned official minitts.cpp. Time is integer 20 ms slots (4/frame).
import {buildPromptBranches,guidance} from "./prompt-conditioning.js";
import {PAUSE_FRAME} from "./neutts-pause.js";
import {fixedNoise} from "./flow-reference.js";
export class SpeechLimitError extends Error{constructor(message){super(message);this.name="SpeechLimitError";}}
export const SPEECH_SEED=2026, FRAME=0, EOS=1, START=2, END=6, DUR=10, EVENTS=111, SLOTS=4;
export function seededUniform(seed){let state=seed>>>0;return ()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return (state+.5)/4294967296;};}
export function sampleEvent(logits,allowed,temp,random){
  if(logits.length!==EVENTS||!logits.every(Number.isFinite)||!(temp>0)||!allowed.length||allowed.some(i=>!Number.isInteger(i)||i<0||i>=EVENTS))throw Error("事件抽样参数无效");
  // Categorical distribution equivalent to the native exponential race,
  // but with a reproducible JS RNG, not the native MT19937 seed sequence.
  const values=allowed.map(i=>logits[i]/Math.max(temp,1e-4)),max=Math.max(...values),p=values.map(v=>Math.exp(v-max));let x=random()*p.reduce((a,b)=>a+b,0);
  for(let i=0;i<p.length;i++){x-=p[i];if(x<=0)return allowed[i];}return allowed.at(-1);
}
export function planReferenceGap(branches,reference,gap,maxFrames){
  if(!Number.isInteger(gap)||gap<0||gap>100)throw Error("参考间隔无效");
  const end=4*branches.referenceFrames+branches.endSlot,kept=Math.min(reference.frames,Math.floor((end+gap)/4)),until=end+gap-kept*4;
  if(kept<branches.referenceFrames||until<0)throw Error("参考间隔向前越界");
  const n=Math.floor(until/4),pause=n<maxFrames?Math.max(0,n-1):0;
  return {gap,kept,until,pause};
}
export class TimedGrammar{
  constructor(units,until,durationFloor=8){if(!Number.isInteger(units)||units<1||!Number.isInteger(until)||until<0)throw Error("时间语法参数无效");this.units=units;this.until=until;this.floor=durationFloor;this.phase="pause";this.timing=[];}
  choices(frames){
    const slot=t=>t-frames*4,forced=(t,event)=>{const o=slot(t);if(o<0)throw Error("时间语法越过事件");return o<4?{forced:event===EOS?EOS:event+o}:{allowed:[FRAME]};};
    if(this.phase==="pause")return forced(this.until,START);
    if(this.phase==="trail")return forced(this.until,EOS);
    if(this.phase==="open")return forced(this.end,END);
    if(this.phase==="stress")return {allowed:Array.from({length:100},(_,i)=>DUR+i+1).filter(c=>this.timing.length||c>=DUR+this.floor)};
    if(this.phase==="gap"){
      const last=this.timing.length===this.units,o=slot(this.lastEnd);
      if(o<0||o>=4)throw Error("END 未处于当前帧");
      const allowed=Array.from({length:100},(_,i)=>i+1).filter(g=>!last||(this.lastEnd+g)%4===0).map(g=>DUR+g);
      if(last){if(o===0)allowed.push(EOS);}else allowed.push(START+o);
      return {allowed};
    }
    throw Error("未知事件语法阶段");
  }
  advance(c,frames){
    const next=this.choices(frames);if(next.forced!==undefined?next.forced!==c:!next.allowed.includes(c))throw Error("非法语音事件 "+c);
    if(c===FRAME||c===EOS)return;
    if(c>=START&&c<END){this.start=frames*4+c-START;this.phase="stress";}
    else if(c>=END&&c<DUR){this.lastEnd=frames*4+c-END;this.timing.push({startSlot:this.start,endSlot:this.lastEnd});this.phase="gap";}
    else if(this.phase==="gap"){this.until=this.lastEnd+c-DUR;this.phase=this.timing.length===this.units?"trail":"pause";}
    else{this.end=this.start+c-DUR;this.phase="open";}
  }
}
const frame=values=>({kind:"frame",values}),event=id=>({kind:"event",id});
export async function generateSpeech(model,prepared,{c,v,flow,signal,onStatus=()=>{},seed=SPEECH_SEED,maxFrames=64,promptCapacity=256,mergeForced=false}){
  const branches=buildPromptBranches(model,prepared,{capacity:promptCapacity}),s=branches.settings,cap=Math.min(prepared.prompt.maxFrames,maxFrames),random=seededUniform(seed);
  let cOut,vOut,frameCount=0,flowCount=0,forcedEvents=0,steps=0,flowMs=0,appendMs=0;
  const latents=[],stream=[];
  async function fill(kv,elements){
    let out;for(let i=0;i<elements.length;){signal?.throwIfAborted();const left=elements.length-i,n=left>=16?16:left>=4?4:mergeForced&&left>=2?2:1;out=await kv.append(elements.slice(i,i+n),{diagnostic:i+n===elements.length?"output":false});i+=n;}
    if(!out?.z||!out?.logits)throw Error("缺少 GPU 主干输出");
    return {z:out.z.slice(-model.zdim),logits:out.logits.slice(-model.events)};
  }
  let t=performance.now();if(mergeForced)[cOut,vOut]=await Promise.all([fill(c,branches.conditioned),fill(v,branches.voiceLess)]);else{cOut=await fill(c,branches.conditioned);vOut=await fill(v,branches.voiceLess);}
  const gap=sampleEvent(guidance(cOut.logits,vOut.logits,s.voiceGuidance),Array.from({length:101},(_,i)=>DUR+i),s.eventTemperature,random)-DUR;
  const refGap=planReferenceGap(branches,prepared.reference,gap,cap),tail=[event(DUR+gap)],pauses=[];
  for(let i=branches.referenceFrames;i<refGap.kept;i++)tail.push(frame(prepared.reference.x.slice(i*model.xdim,(i+1)*model.xdim)));
  for(let i=0;i<refGap.pause;i++){const x=PAUSE_FRAME.slice();pauses.push(frame(x));latents.push(x);stream.push(-1);frameCount++;}
  cOut=await fill(c,[...tail,...pauses]);if(pauses.length)vOut=await fill(v,pauses);
  const prefillMs=performance.now()-t,gram=new TimedGrammar(prepared.prompt.wordCount,refGap.until,s.durationFloor);
  t=performance.now();
  while(steps<=4*cap){
    signal?.throwIfAborted();
    const choice=gram.choices(frameCount),logits=guidance(cOut.logits,vOut.logits,s.voiceGuidance),cls=choice.forced??sampleEvent(logits,choice.allowed,s.eventTemperature,random);
    if(choice.forced!==undefined)forcedEvents++;
    gram.advance(cls,frameCount);
    if(cls===EOS){
      if(gram.timing.length!==prepared.prompt.wordCount||!flowCount||frameCount>=cap||gram.timing.at(-1).endSlot>frameCount*4)throw Error("语音结束但朗读单元或声学帧不完整");
      const x=new Float32Array(frameCount*model.xdim);latents.forEach((a,i)=>x.set(a,i*model.xdim));
      return {latents:x,stream,unitTiming:gram.timing,refGap,frameCount,flowCount,forcedEvents,steps:steps+1,eos:true,prefillMs,generationMs:performance.now()-t,flowMs,appendMs,seed,cap};
    }
    let el;
    if(cls===FRAME){
      if(frameCount+1>=cap)throw new SpeechLimitError("生成达到实验帧上限，拒绝截断音频；请缩短测试文本或调整种子");
      const noise=fixedNoise(model.xdim,(seed+Math.imul(steps+1,2654435761))>>>0).map(q=>q*Math.sqrt(s.temperature)),start=performance.now();
      const r=await flow.generate(guidance(cOut.z,vOut.z,s.voiceGuidance),noise);flowMs+=performance.now()-start;
      if(!(r.latent instanceof Float32Array)||r.latent.length!==model.xdim||!r.latent.every(Number.isFinite))throw Error("Flow 生成无效帧");
      const values=r.latent.slice();latents.push(values);el=frame(values);stream.push(-1);frameCount++;flowCount++;
    }else{el=event(cls);stream.push(cls);}
    const elements=[el];steps++;
    // The next forced START/END is independent of logits. Batch it with
    // the preceding token while keeping grammar, noise step index and RNG unchanged.
    if(mergeForced&&steps<=4*cap){
      const next=gram.choices(frameCount).forced;
      if(next!==undefined&&next!==EOS){gram.advance(next,frameCount);stream.push(next);elements.push(event(next));forcedEvents++;steps++;}
    }
    const start=performance.now();if(mergeForced)[cOut,vOut]=await Promise.all([fill(c,elements),fill(v,elements)]);else{cOut=await fill(c,elements);vOut=await fill(v,elements);}appendMs+=performance.now()-start;
    onStatus("真实中文事件采样："+gram.timing.length+"/"+gram.units+" 朗读单元，"+frameCount+" 帧…");
  }
  throw new SpeechLimitError("语音事件上限，未产生 EOS");
}
