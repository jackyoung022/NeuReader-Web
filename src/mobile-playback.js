import {pcm16,wavBlob,silence16} from "./wav.js";
import {timingAt} from "./timing.js";
const abort=()=>new DOMException("朗读已停止","AbortError");
export function mobilePlatform(nav=globalThis.navigator){
  const ua=nav?.userAgent||"",platform=nav?.platform||"";
  if(/iPhone|iPad|iPod/i.test(ua)||/iPhone|iPad|iPod/i.test(platform)||(/Mac/.test(platform)&&(nav?.maxTouchPoints??0)>1))return "ios";
  return /Android/i.test(ua)||nav?.userAgentData?.platform==="Android"?"android":"desktop";
}
export function preferPlaybackSession(nav=globalThis.navigator){
  // Safari supports this where available; older WebKit still uses the media
  // element's native playback route. No permission prompt or microphone.
  try{if(nav?.audioSession)nav.audioSession.type="playback";}catch{}
}
export function withAudioTimeout(promise,ms=3500){
  let timer;return Promise.race([Promise.resolve(promise),new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error("音频输出未启动，请确认媒体音量后再次点击播放")),ms);})]).finally(()=>clearTimeout(timer));
}
export class PlaybackClock{
  constructor(now=()=>performance.now()/1000){this.now=now;this.total=0;this.state="suspended";this.from=0;}
  get currentTime(){return this.total+(this.state==="running"?Math.max(0,this.now()-this.from):0);}
  resume(){if(this.state!=="running"){this.from=this.now();this.state="running";}}
  suspend(){if(this.state==="running"){this.total=this.currentTime;this.state="suspended";}}
}
// Native HTML media output for Apple mobile devices. The local WAV is created
// only from verified NeuTTS PCM; no system TTS, recording or remote inference.
// A single media element is primed from the user's click and reused.
export class NativeAudioOutput{
  constructor({createAudio=()=>{const a=document.createElement("audio");a.hidden=true;a.preload="auto";a.playsInline=true;document.body.append(a);return a;},onInterruption=()=>{},clock=new PlaybackClock()}={}){
    this.createAudio=createAudio;this.onInterruption=onInterruption;this.clock=clock;this.paused=false;this.current=null;this.url=null;
  }
  replace(blob){
    if(!this.audio)this.audio=this.createAudio();
    const old=this.url;this.url=URL.createObjectURL(blob);this.audio.src=this.url;
    if(old)URL.revokeObjectURL(old);
  }
  unlock(){
    preferPlaybackSession();this.paused=false;
    // Synchronously start actual media playback in the trusted click handler.
    // Silence is only the priming signal, not the speech.
    this.replace(wavBlob([silence16(80)]));
    const attempt=this.audio.play();
    return withAudioTimeout(attempt).then(()=>{if(!this.paused)this.clock.resume();});
  }
  play(data,{rate=1,onPlaying,onBoundary}={}){
    if(!this.audio)throw Error("音频未解锁，请点击播放");
    const audio=this.audio,seconds=data.pcm.length/data.sampleRate;
    this.replace(wavBlob([pcm16(data.pcm)],data.sampleRate));
    audio.playbackRate=rate;audio.defaultPlaybackRate=rate;
    return new Promise((resolve,reject)=>{
      const ticket={started:false,closed:false,waiting:false,resolve,reject};
      this.current=ticket;
      const valid=()=>this.current===ticket&&!ticket.closed;
      const cleanup=()=>{ticket.closed=true;clearInterval(ticket.timer);clearTimeout(ticket.startTimer);for(const [name,fn] of Object.entries(events))audio.removeEventListener(name,fn);if(this.current===ticket)this.current=null;};
      const tick=()=>{if(!valid()||!ticket.started)return;const t=Math.min(seconds,Math.max(0,audio.currentTime||0)),word=timingAt(data.timings||[],t);onBoundary?.(word?.at??-1,word?.len??0,t/seconds);};
      const hold=()=>{if(!valid()||ticket.waiting)return;ticket.waiting=true;this.paused=true;this.clock.suspend();this.onInterruption("音频输出已暂停 · 点击播放继续");};
      const events={
        playing:()=>{if(!valid()||this.paused)return;ticket.waiting=false;this.clock.resume();clearTimeout(ticket.startTimer);if(!ticket.started){ticket.started=true;onPlaying?.({...data,scheduledAt:this.clock.currentTime});}},
        pause:()=>{if(valid()&&ticket.started&&!this.paused&&!audio.ended)hold();},
        ended:()=>{if(!valid())return;const endAt=this.clock.currentTime;cleanup();onBoundary?.(-1,0,1);resolve({cacheHit:data.cacheHit,metrics:data.metrics,seconds,alignedRanges:data.timings?.length??0,underruns:0,endAt});},
        error:()=>{if(!valid())return;cleanup();reject(Error("iOS 媒体解码失败，请重新点击播放"));},
        timeupdate:tick
      };
      ticket.attempt=()=>{if(!valid()||this.paused)return;ticket.waiting=false;clearTimeout(ticket.startTimer);ticket.startTimer=setTimeout(hold,8000);try{Promise.resolve(audio.play()).catch(error=>{if(!valid()||this.paused)return;if(error?.name==="NotAllowedError"||error?.name==="AbortError")hold();else{cleanup();reject(error);}});}catch(error){cleanup();reject(error);}};
      ticket.cancel=()=>{if(!valid())return;cleanup();audio.pause();reject(abort());};
      for(const [name,fn] of Object.entries(events))audio.addEventListener(name,fn);
      ticket.timer=setInterval(tick,80);ticket.attempt();
    });
  }
  pause(){this.paused=true;this.clock.suspend();this.audio?.pause();}
  resume(){this.paused=false;this.clock.resume();this.current?.attempt();}
  stop(){this.paused=true;this.clock.suspend();this.current?.cancel();this.audio?.pause();if(this.url){this.audio?.removeAttribute("src");URL.revokeObjectURL(this.url);this.url=null;}}
}
// Limit lookahead to nearby segments. The decision is based on measured RTF,
// not the number of advertised cores. Slow hardware needs extra ready audio.
export function needsMobileLead(data,rate=1){
  const effective=(data?.metrics?.rtf??0)*rate;
  const seconds=data?.seconds??data?.metrics?.seconds??(data?.pcm?.length??0)/(data?.sampleRate??24000);
  return seconds/rate<3||(!data?.cacheHit&&effective>=.85);
}
