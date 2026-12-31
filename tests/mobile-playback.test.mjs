import test from "node:test";
import assert from "node:assert/strict";
import {mobilePlatform,NativeAudioOutput,PlaybackClock,needsMobileLead,preferPlaybackSession,withAudioTimeout} from "../src/mobile-playback.js";
import {NeuralSpeech} from "../src/engines.js";
import {StreamingPlayer} from "../src/stream-player.js";
const sample={pcm:new Float32Array(24000).fill(.2),sampleRate:24000,timings:[{at:0,len:1,start:0,end:.5}],metrics:{rtf:1.3}};
test("iPhone/iPad use native output, Android uses mobile buffer, desktop remains unchanged",()=>{
  assert.equal(mobilePlatform({userAgent:"iPhone OS 26"}),"ios");
  assert.equal(mobilePlatform({userAgent:"Mozilla/5.0 (Macintosh)",platform:"MacIntel",maxTouchPoints:5}),"ios");
  assert.equal(mobilePlatform({userAgent:"Mozilla Android 15; vivo X200 Pro mini"}),"android");
  assert.equal(mobilePlatform({userAgent:"Macintosh",platform:"MacIntel",maxTouchPoints:0}),"desktop");
  const native=new NeuralSpeech(()=>{},{platform:"ios"});assert.ok(native.native);
  assert.equal(new NeuralSpeech().native,null);
  const nav={audioSession:{type:"auto"}};preferPlaybackSession(nav);assert.equal(nav.audioSession.type,"playback");
});
class FakeAudio extends EventTarget{
  constructor(){super();this.plays=[];this.currentTime=0;this.ended=false;}
  play(){this.plays.push(this.src);this.ended=false;queueMicrotask(()=>this.dispatchEvent(new Event("playing")));return Promise.resolve();}
  pause(){this.dispatchEvent(new Event("pause"));}
  removeAttribute(name){delete this[name];}
  end(){this.ended=true;this.dispatchEvent(new Event("ended"));}
}
test("native player primes within the gesture, reuses one element, decodes real PCM WAV and preserves pause clock",async()=>{
  let now=0,created=0;const audio=new FakeAudio(),clock=new PlaybackClock(()=>now);
  const player=new NativeAudioOutput({createAudio:()=>{created++;return audio;},clock});
  try{
    const unlocked=player.unlock();assert.equal(audio.plays.length,1);await unlocked;
    let playing=0,boundaries=[];const done=player.play(sample,{rate:1,onPlaying:()=>playing++,onBoundary:(...args)=>boundaries.push(args)});
    await Promise.resolve();assert.equal(created,1);assert.equal(playing,1);
    const wav=await(await fetch(audio.src)).arrayBuffer(),view=new DataView(wav);assert.equal(view.getUint32(24,true),24000);assert.equal(view.getUint32(40,true),48000);assert.notEqual(view.getInt16(44,true),0);
    audio.currentTime=.3;audio.dispatchEvent(new Event("timeupdate"));assert.deepEqual(boundaries.at(-1),[0,1,.3]);
    now=.3;player.pause();now=3;assert.equal(clock.currentTime,.3);player.resume();await Promise.resolve();
    now=3.7;audio.end();const result=await done;assert.equal(result.seconds,1);assert.ok(Math.abs(result.endAt-1)<.001);
  }finally{player.stop();}
});
test("native audio blocked after synthesis waits for a fresh click and resumes the same payload",async()=>{
  const audio=new FakeAudio(),messages=[],player=new NativeAudioOutput({createAudio:()=>audio,onInterruption:m=>messages.push(m)});
  try{
    await player.unlock();
    const play=audio.play.bind(audio);audio.play=()=>Promise.reject(new DOMException("blocked","NotAllowedError"));
    const done=player.play(sample);await new Promise(resolve=>setImmediate(resolve));assert.equal(player.paused,true);assert.equal(messages.length,1);
    const same=audio.src;audio.play=play;player.resume();await Promise.resolve();assert.equal(audio.src,same);audio.end();assert.equal((await done).seconds,1);
  }finally{player.stop();}
});
test("native stop cancels waiting playback without replaying stale PCM",async()=>{
  const audio=new FakeAudio(),player=new NativeAudioOutput({createAudio:()=>audio});await player.unlock();const done=player.play(sample);player.stop();await assert.rejects(done,{name:"AbortError"});assert.equal(player.current,null);assert.equal(player.url,null);
});
test("blocked audio promise times out instead of indefinitely spinning",async()=>{await assert.rejects(withAudioTimeout(new Promise(()=>{}),5),/音频输出未启动/);});
test("mobile lead buffers one extra sentence only when needed; desktop starts immediately",async()=>{
  assert.equal(needsMobileLead({metrics:{seconds:6,rtf:.3}},1),false);
  assert.equal(needsMobileLead({metrics:{seconds:6,rtf:1.2}},1),true);
  assert.equal(needsMobileLead({metrics:{seconds:1,rtf:.2},cacheHit:true},1),true);
  const engine=new NeuralSpeech(()=>{},{platform:"android"}),seen=[];
  engine.synthesize=async(text)=>{seen.push(text);return sample;};
  await engine.prepareMobileLead(["！","甲。","乙。","丙。"],{rate:1});assert.deepEqual(seen,["甲。","乙。"]);
  await engine.prefetchWindow(["甲。","乙。","丙。","丁。"],{});assert.deepEqual(seen.slice(2),["甲。","乙。","丙。"]);
  const desktop=new NeuralSpeech();desktop.synthesize=()=>{throw Error("unexpected mobile lead");};await desktop.prepareMobileLead(["甲。"],{rate:1});
});
test("mobile memory cache is bounded and can be cleared without clearing books or model",()=>{
  const engine=new NeuralSpeech(()=>{},{platform:"android"});for(let i=0;i<20;i++)engine.rememberAudio(String(i),sample);
  assert.equal(engine.readyAudio.size,8);assert.ok(!engine.readyAudio.has("0"));engine.clearReadyAudio();assert.equal(engine.readyAudio.size,0);assert.equal(engine.readyBytes,0);
});
test("Android streaming waits for a meaningful rebuffer after an underrun",async()=>{
  const sources=[],ctx={currentTime:0,destination:{},createBuffer(_n,len,r){return {duration:len/r,copyToChannel(){}};},createBufferSource(){const src={playbackRate:{},connect(){},disconnect(){},start(when){this.when=when;},stop(){}};sources.push(src);return src;}};
  const player=new StreamingPlayer(ctx,{minBufferSeconds:1.25});
  try{
    player.push(new Float32Array(10000));assert.equal(sources.length,0);
    player.push(new Float32Array(20000));assert.equal(sources.length,2);
    ctx.currentTime=2;player.push(new Float32Array(3000));assert.equal(sources.length,2);assert.equal(player.underruns,1);
    player.push(new Float32Array(27000));assert.equal(sources.length,4);assert.equal(player.underruns,1);
    assert.ok(player.gapSeconds>.1);
  }finally{player.cancel();}
});
