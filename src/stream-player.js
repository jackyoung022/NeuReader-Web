import {timingAt} from "./timing.js";
const abort=()=>new DOMException("朗读已停止","AbortError");
// Scheduling uses the AudioContext clock, which freezes when suspended. A slow
// synthesizer may underrun; never disguise an underrun by advancing the text.
export class StreamingPlayer {
  constructor(context,{rate=1,onPlaying,onBoundary,onBuffering,minBufferSeconds=.30}={}){
    this.context=context;this.rate=rate;this.minBufferSamples=Math.round(minBufferSeconds*24000*rate);this.mobileBuffer=minBufferSeconds>.30;this.bufferedSamples=0;this.rebuffering=false;this.onPlaying=onPlaying;this.onBoundary=onBoundary;this.onBuffering=onBuffering;
    this.sources=new Set();this.spans=[];this.partialTimings=[];this.sourceLength=0;this.partialProgress=0;this.buffered=[];this.sampleCount=0;this.finished=false;this.started=false;this.closed=false;this.underruns=0;this.gapSeconds=0;
    this.done=new Promise((resolve,reject)=>{this.resolve=resolve;this.reject=reject;});this.done.catch(()=>{});
    this.timer=setInterval(()=>this.tick(),40);
  }
  push(pcm,info){
    if(this.closed)return;
    if(!(pcm instanceof Float32Array)||!pcm.length||!pcm.every(Number.isFinite))throw Error("流式 PCM 无效");
    if(info!==undefined){
      const start=this.sampleCount/24000,end=start+pcm.length/24000;
      if(!Number.isInteger(info.sourceLength)||info.sourceLength<1||this.sourceLength&&this.sourceLength!==info.sourceLength||!Array.isArray(info.timings)||info.timings.some((t,i)=>!Number.isInteger(t.at)||!Number.isInteger(t.len)||t.at<0||t.len<1||t.at+t.len>info.sourceLength||!Number.isFinite(t.start)||!Number.isFinite(t.end)||t.start<start-.00001||t.end>end+.00001||t.end<=t.start||(i&&t.start<info.timings[i-1].end-.00001)))throw Error("流式分段时间戳无效");
      this.sourceLength=info.sourceLength;this.partialTimings.push(...info.timings);
    }
    this.buffered.push(pcm);this.sampleCount+=pcm.length;this.bufferedSamples+=pcm.length;
    if(this.mobileBuffer&&this.started&&this.next<this.context.currentTime-.03&&!this.rebuffering){this.rebuffering=true;this.underruns++;this.buffering(true);}
    if(this.rebuffering&&this.bufferedSamples<this.minBufferSamples)return;
    if(this.started||this.sampleCount>=this.minBufferSamples)this.flush(); // Start only after the target amount of playable audio is buffered.
  }
  flush(){
    if(!this.buffered.length||this.closed)return;
    const now=this.context.currentTime;
    if(this.started&&this.next<now&&!this.rebuffering){this.underruns++;this.buffering(true);}
    let when=this.started?Math.max(this.next,now+.015):now+.08;
    if(this.started)this.gapSeconds+=Math.max(0,when-this.next);
    let offset=this.spans.length?this.spans.at(-1).offset+this.spans.at(-1).seconds:0;
    for(const pcm of this.buffered){
      const buffer=this.context.createBuffer(1,pcm.length,24000);buffer.copyToChannel(pcm,0);
      const source=this.context.createBufferSource();source.buffer=buffer;source.playbackRate.value=this.rate;source.connect(this.context.destination);
      const end=when+buffer.duration/this.rate;
      this.spans.push({start:when,end,offset,seconds:buffer.duration});this.sources.add(source);
      source.onended=()=>{this.sources.delete(source);source.disconnect();this.tick();};
      source.start(when);when=end;offset+=buffer.duration;
    }
    this.next=when;this.buffered=[];this.bufferedSamples=0;this.rebuffering=false;
    if(!this.started){this.started=true;this.onPlaying?.({...(this.data??{cacheHit:false,streaming:true}),scheduledAt:this.spans[0].start});}
    this.buffering(false);
  }
  finish(data){
    if(this.closed)return;
    if(!(data?.pcm instanceof Float32Array)||!data.pcm.length)throw Error("流式合成未返回有效音频");
    this.data=data;this.finished=true;
    if(!this.sampleCount){this.push(data.pcm);} // cache hit or shared prefetch
    if(this.sampleCount!==data.pcm.length)throw Error("流式 PCM 与完整合成长度不一致");
    this.flush();this.tick();
  }
  buffering(value){if(value!==this.isBuffering){this.isBuffering=value;this.onBuffering?.(value);}}
  tick(){
    if(this.closed||!this.started)return;
    const now=this.context.currentTime;
    let seconds=0,playing=false;
    for(const span of this.spans){
      if(now<span.start)break;
      if(now<span.end){seconds=span.offset+(now-span.start)*this.rate;playing=true;break;}
      seconds=span.offset+span.seconds;
    }
    if(this.data){const ratio=Math.min(1,seconds/(this.data.pcm.length/24000));const word=timingAt(this.data.timings||[],seconds);this.onBoundary?.(word?.at??-1,word?.len??0,ratio);}
    else{
      // Per-fragment WebGPU event timestamps arrive with PCM. Highlight only
      // real matched ranges before the final result; interim progress is text
      // position, not an estimate of the unfinished total audio duration.
      if(this.sourceLength){const word=timingAt(this.partialTimings,seconds);if(word)this.partialProgress=Math.max(this.partialProgress,word.at/this.sourceLength);this.onBoundary?.(word?.at??-1,word?.len??0,this.partialProgress);}
      if(!playing&&!this.finished&&now>=this.next)this.buffering(true);
    }
    if(this.finished&&!this.sources.size&&now>=this.next){this.closed=true;clearInterval(this.timer);this.onBoundary?.(-1,0,1);this.resolve({underruns:this.underruns,gapSeconds:this.gapSeconds,endAt:this.next});}
  }
  cancel(error=abort()){
    if(this.closed)return;this.closed=true;clearInterval(this.timer);
    for(const source of this.sources){source.onended=null;try{source.stop();source.disconnect();}catch{}}
    this.sources.clear();this.buffered=[];this.reject(error);
  }
}
