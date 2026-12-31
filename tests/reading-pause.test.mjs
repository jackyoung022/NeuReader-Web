import test from "node:test";
import assert from "node:assert/strict";
import {prepareBook,prepareSelection,readingPause,pauseProfile} from "../src/reading.js";
import {createPlaybackGap} from "../src/playback-gap.js";
import {NeuralSpeech} from "../src/engines.js";
import {silence16,wavBlob} from "../src/wav.js";

test("自然段、标题、章节优先于句尾标点；跳过独立符号但不改变索引",()=>{
  const fixture=prepareBook({chapters:[
    {blocks:[{kind:"p",text:"第一句。第二句。"},
      {kind:"p",text:"！"},{kind:"p",text:"新的一段。"},
      {kind:"h",text:"小标题"},{kind:"p",text:"标题之后。"}]},
    {blocks:[{kind:"p",text:"新的一章。"}]}
  ]});
  const readable=fixture.all.filter(x=>x.speakable);
  assert.deepEqual(readable.map(x=>x.global),[0,1,3,4,5,6]);
  const gaps=readable.map((item,i)=>readingPause(item,readable[i+1]));
  assert.deepEqual(gaps.map(x=>x.kind),["sentence","paragraph","heading","heading","chapter",null]);
  assert.deepEqual(gaps.map(x=>x.ms),[380,850,1050,1050,1500,0]);
  assert.equal(fixture.pauseTailMs[0],4830);
  assert.equal(fixture.pauseTailMs[1],4450);
  assert.equal(fixture.pauseTailMs[2],3600);
  assert.equal(fixture.pauseTailMs[6],0);
  assert.equal(readingPause(fixture.all[1],fixture.all[2]).ms,0);
});

test("停顿档位、同段分句及技术分块均有明确语义",()=>{
  const a={text:"第一句。",chapter:0,block:0}, b={text:"第二句。",chapter:0,block:1};
  for(const [profile,ms] of [["off",0],["compact",510],["natural",850],["relaxed",1275],["bad",850]])assert.equal(readingPause(a,b,profile).ms,ms);
  assert.equal(pauseProfile(null),"natural");
  assert.equal(readingPause({...a,text:"“第一句。”"},{...b,block:0}).kind,"sentence");
  assert.equal(readingPause({...a,text:"半句话，"},{...b,block:0}).ms,220);
  assert.equal(readingPause({...a,text:"很长的文字"},{...b,block:0}).ms,120);
  assert.equal(readingPause(null,a).ms,0);
  assert.equal(readingPause(b,null).ms,0);
});

test("选区保留自然换段，连续文本不平白变成自然段",()=>{
  const items=prepareSelection("甲。乙。\n\n！\n丙。").filter(x=>x.speakable);
  assert.deepEqual(items.map(x=>x.text),["甲。","乙。","丙。"]);
  assert.equal(readingPause(items[0],items[1]).ms,380);
  assert.equal(readingPause(items[1],items[2]).ms,850);
});

test("停顿使用音频时钟，暂停期间不会提前开始下一段",async()=>{
  let paused=false,settled=false;
  const context={state:"running",currentTime:1};
  const gap=createPlaybackGap(context,1,850,{isPaused:()=>paused});
  gap.done.then(()=>{settled=true;});
  try{
    context.currentTime=1.5;gap.tick();await Promise.resolve();assert.equal(settled,false);
    paused=true;context.state="suspended";context.currentTime=1.86;gap.tick();await Promise.resolve();assert.equal(settled,false);
    paused=false;context.state="running";gap.tick();
    assert.equal((await gap.done).target,1.85);assert.equal(settled,true);
  }finally{gap.cancel();}
});

test("停止、取消和音频上下文关闭立即解除停顿",async()=>{
  const context={state:"running",currentTime:0,resume:async()=>{},suspend:async()=>{}};
  const speech=new NeuralSpeech();speech.context=context;
  const wait=speech.waitForGap(0,1500);speech.stop();await assert.rejects(wait,{name:"AbortError"});assert.equal(speech.gapWait,null);
  const controller=new AbortController(),gap=createPlaybackGap(context,0,1500,{signal:controller.signal});
  controller.abort();await assert.rejects(gap.done,{name:"AbortError"});
  const closed=createPlaybackGap(context,0,850);context.state="closed";closed.tick();await assert.rejects(closed.done,/已关闭/);
  context.state="running";context.currentTime=10;
  assert.equal((await speech.waitForGap(9,380)).resumedAt,10);
});

test("WAV 导出停顿为准确的 24kHz 零样本，不更改原始 PCM",async()=>{
  const before=new Uint8Array([1,2]),after=new Uint8Array([3,4]);
  const gap=silence16(850);assert.equal(gap.length,40800);assert.ok(gap.every(x=>x===0));
  const blob=wavBlob([before,gap,after]),bytes=new Uint8Array(await blob.arrayBuffer());
  assert.equal(new DataView(bytes.buffer).getUint32(40,true),40804);
  assert.deepEqual([...bytes.slice(44,46)],[1,2]);assert.deepEqual([...bytes.slice(-2)],[3,4]);
  assert.equal(silence16(0).length,0);
});
