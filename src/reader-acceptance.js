// End-to-end reader acceptance uses exactly the production NeuralSpeech API.
// Headless Web Audio scheduling is measurable; speaker audibility/quality is
// NOT established by this test. Never clear the person's existing cache.
import {CONTINUOUS_CASES} from "./benchmark.js";
import {isSpeakableText,nextSpeakableTexts,readingPause} from "./reading.js";
import {modelStatus} from "./model.js";
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
export async function runReaderAcceptance(speech,device,{signal,onStatus=()=>{}}={}){
  signal?.throwIfAborted();speech.stop();speech.disposeWorker();
  const start=performance.now(),before={...speech.stats};await speech.unlock();signal?.throwIfAborted();
  const config={device,language:"zh",voice:"mei",rate:1,streaming:true};
  const sequence=["！",CONTINUOUS_CASES[0],"……","？！",CONTINUOUS_CASES[1],"💡",CONTINUOUS_CASES[2],"——",CONTINUOUS_CASES[3],"！"];
  // Two sentences in one block, a new paragraph, then a new chapter.
  const items=CONTINUOUS_CASES.map((text,i)=>({text,chapter:i===3?1:0,block:i===2?1:0,blockKind:"p"}));
  const records=[],skippedSymbols=[];let previousEnd=null,pauseCheck=null,gapPauseCheck=null;
  for(let position=0;position<sequence.length;position++){
    signal?.throwIfAborted();const text=sequence[position],index=records.length;
    if(!isSpeakableText(text)){
      // Both normal and streaming modes must skip rather than wait for PCM.
      for(const streaming of [false,true]){
        const data=await speech.speak(text,{...config,streaming,onPlaying:()=>{throw Error("独立符号意外开始播放");}});
        if(!data?.skipped||data.pcm.length!==0)throw Error("独立符号未被安全跳过");
      }
      skippedSymbols.push({position,text});continue;
    }
    const gap=readingPause(items[index-1],items[index]);
    if(previousEnd!==null){
      onStatus(`验证自然停顿 · ${gap.kind} ${gap.ms} ms …`);
      const spacing=speech.waitForGap(previousEnd,gap.ms,{signal});
      let gapDone=false;spacing.then(()=>{gapDone=true;},()=>{});
      if(index===2){
        // Pause DURING a paragraph gap, not during a spoken sample.
        await wait(100);signal?.throwIfAborted();speech.pause();
        await wait(100);const a=speech.context.currentTime,state=speech.context.state;
        await wait(250);const b=speech.context.currentTime;
        const stillWaiting=!gapDone;
        signal?.throwIfAborted();speech.resume();
        gapPauseCheck={state,deltaSeconds:b-a,stillWaiting,passed:stillWaiting&&state==="suspended"&&Math.abs(b-a)<.03};
      }
      await spacing;
    }
    onStatus(`真实连续播放 ${index+1}/${CONTINUOUS_CASES.length} …`);
    let scheduledAt=null,playedAt=null,pauseTask=null;
    const data=await speech.speak(text,{...config,onPlaying:info=>{
      scheduledAt=info.scheduledAt;playedAt=performance.now();
      // Same bounded two-segment window as the reader.
      speech.prefetchWindow(nextSpeakableTexts(sequence,position+1,2),config);
      if(index===1){
        pauseTask=(async()=>{await wait(250);if(signal?.aborted)return;
          speech.pause();await wait(100);const a=speech.context.currentTime,state=speech.context.state;
          await wait(250);const b=speech.context.currentTime;
          if(signal?.aborted)return;speech.resume();return {state,deltaSeconds:b-a,passed:state==="suspended"&&Math.abs(b-a)<.03};
        })();
      }
    }});
    signal?.throwIfAborted();if(pauseTask)pauseCheck=await pauseTask;
    if(!data||!Number.isFinite(scheduledAt)||!Number.isFinite(data.endAt)||!Number.isFinite(data.seconds)||data.seconds<=0||data.alignedRanges<=0)throw Error("连续播放返回的真实音频或对齐数据无效");
    if(device==="webgpu"&&(data.metrics?.backend!=="webgpu"||data.metrics?.adapter?.isFallbackAdapter!==false||!data.metrics?.fragments?.length||data.metrics.fragments.some(f=>!f.eos)))throw Error("连续朗读未使用完整硬件 WebGPU 推理");
    const transitionGapMs=previousEnd===null?null:Math.max(0,scheduledAt-previousEnd)*1000;
    if(transitionGapMs!==null&&transitionGapMs<gap.ms-30)throw Error("自然停顿短于目标时间");
    records.push({pauseKind:gap.kind,plannedPauseMs:gap.ms,unplannedGapMs:transitionGapMs===null?null:Math.max(0,transitionGapMs-gap.ms),backend:data.metrics?.backend,requestIndex:data.metrics?.requestIndex,fragments:data.metrics?.fragments,index,text,scheduledAt,endAt:data.endAt,waitToScheduleMs:playedAt-start,transitionGapMs,cacheHit:data.cacheHit,seconds:data.seconds,underruns:data.underruns,innerGapMs:(data.gapSeconds??0)*1000,rtf:data.metrics?.rtf,alignedRanges:data.alignedRanges});
    previousEnd=data.endAt;
  }
  if(!pauseCheck?.passed||!gapPauseCheck?.passed)throw Error("Web Audio 朗读或段间暂停时钟验证失败");
  return {device,pauseProfile:"natural",gapPauseCheck,plannedPauseTotalMs:records.reduce((n,r)=>n+r.plannedPauseMs,0),unplannedGapMaxMs:Math.max(0,...records.slice(1).map(r=>r.unplannedGapMs)),workersCreated:speech.stats.workers-before.workers,segments:records,skippedSymbols,pauseCheck,firstScheduledMs:records[0].waitToScheduleMs,transitionGapMaxMs:Math.max(0,...records.slice(1).map(r=>r.transitionGapMs)),innerGapTotalMs:records.reduce((n,r)=>n+r.innerGapMs,0),underruns:records.reduce((n,r)=>n+r.underruns,0),freshSegments:records.filter(r=>!r.cacheHit).length,actualSyntheses:speech.stats.syntheses-before.syntheses,cacheHits:speech.stats.cacheHits-before.cacheHits,elapsedMs:performance.now()-start};
}
export async function runWarmAcceptance(speech,device,{signal,onStatus=()=>{}}={}){
  speech.stop();speech.disposeWorker();signal?.throwIfAborted();
  if(!(await modelStatus()).ready)throw Error("刷新后未找到已导入权重");
  const start=performance.now(),items=[];
  for(let i=0;i<CONTINUOUS_CASES.length;i++){
    signal?.throwIfAborted();onStatus(`验证本地音频缓存 ${i+1}/${CONTINUOUS_CASES.length} …`);
    const itemStart=performance.now();const data=await speech.synthesize(CONTINUOUS_CASES[i],{device,language:"zh",voice:"mei"});
    if(!data.cacheHit||speech.worker)throw Error("缓存未命中，或不必要地重新初始化了模型");
    if(device==="webgpu"&&data.metrics?.backend!=="webgpu")throw Error("WebGPU 缓存来源错误");
    items.push({backend:data.metrics?.backend,text:CONTINUOUS_CASES[i],cacheHit:data.cacheHit,samples:data.pcm.length,lookupMs:performance.now()-itemStart});
  }
  return {device,modelCached:true,workerCreated:false,items,elapsedMs:performance.now()-start};
}
