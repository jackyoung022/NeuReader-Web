import test from "node:test";
import assert from "node:assert/strict";
import {isSpeakableText,nextSpeakableIndex,nextSpeakableTexts,prepareBook,splitText,progress} from "../src/reading.js";
import {NeuralSpeech} from "../src/engines.js";
import {StreamingPlayer} from "../src/stream-player.js";
import {inspectGGUF,extractQ8Matrix,halfToFloat} from "../src/gguf-inspect.js";
import {q8Reference,compareQ8Output} from "../src/webgpu-probe.js";

test("only non-speakable fragments are skipped, without changing original book indices",()=>{
  for(const text of ["！","?!","……","——","💡","\u200b"," \n","《》",""])assert.equal(isSpeakableText(text),false,text);
  for(const text of ["你好！","2026年！","2026","English","中文……","é","日本語"])assert.equal(isSpeakableText(text),true,text);
  const blocks=["！你好？！\n……","💡","下一章。\n——"];
  const book=prepareBook({chapters:[{blocks:blocks.slice(0,2).map(text=>({text}))},{blocks:[{text:blocks[2]}]}]});
  assert.deepEqual(book.all.map(i=>i.text),blocks.flatMap(t=>splitText(t)));
  assert.deepEqual(book.all.map(i=>i.global),book.all.map((_,i)=>i));
  const readable=book.all.filter(i=>i.speakable);
  assert.deepEqual(readable.map(i=>i.text),["你好？","下一章。"]);
  assert.equal(nextSpeakableIndex(book.all,0),readable[0].global);
  assert.equal(nextSpeakableIndex(book.all,readable[0].global+1),readable[1].global);
  assert.equal(nextSpeakableIndex(book.all,readable[1].global+1),-1);
  assert.equal(nextSpeakableIndex(["！","……"]),-1);
  assert.deepEqual(nextSpeakableTexts(book.all,0,2),["你好？","下一章。"]);
  assert.ok(book.all.filter(i=>!i.speakable).every(i=>i.weight===0));
  assert.equal(progress(book,book.all.length-1,1).percent,100);
});

test("standalone symbols never allocate audio, initialize a model, or enter audio cache",async()=>{
  const speech=new NeuralSpeech();
  speech.initialize=()=>{throw Error("unexpected initialization");};
  const boundaries=[];
  for(const streaming of [false,true]){
    for(const text of ["！","——","💡","?!"]){
      const data=await speech.speak(text,{streaming,device:"wasm-mt4",onPlaying(){assert.fail("unexpected audio");},onBoundary:(...args)=>boundaries.push(args)});
      assert.equal(data.skipped,true);assert.equal(data.pcm.length,0);assert.equal(data.seconds,0);assert.equal(data.cacheHit,false);
    }
  }
  assert.equal((await speech.speakStreaming("！",{onPlaying(){assert.fail("unexpected audio");}})).skipped,true);
  assert.equal((await speech.synthesize("……",{device:"wasm-mt4"},false)).skipped,true);
  assert.equal(speech.worker,undefined);assert.deepEqual(speech.stats,{syntheses:0,cacheHits:0,workers:0});
  assert.deepEqual(boundaries,Array.from({length:8},()=>[-1,0,1]));
  const seen=[];speech.prefetch=async text=>seen.push(text);
  await speech.prefetchWindow(["！","一","……","💡","二","三"],{});
  assert.deepEqual(seen,["一","二"]);
});

test("empty stream terminates as an error instead of waiting indefinitely",async()=>{
  const player=new StreamingPlayer({currentTime:0});
  try{assert.throws(()=>player.finish({pcm:new Float32Array(0)}),/未返回有效音频/);}
  finally{player.cancel();}
  await assert.rejects(player.done,/已停止/);
});

// Tiny artificial GGUF, not NeuTTS model material.
function fixture(){
  const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
  const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
  const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);
  const header=Buffer.concat([Buffer.from("GGUF"),u32(3),u64(1),u64(1),str("general.alignment"),u32(4),u32(32),str("w"),u32(2),u64(32),u64(2),u32(8),u64(0)]);
  const weights=Buffer.alloc(68);
  weights.writeUInt16LE(0x3800,0);weights.fill(0xff,2,34);
  weights.writeUInt16LE(0x3c00,34);weights.fill(0x80,36,68);
  return Buffer.concat([header,Buffer.alloc((32-header.length%32)%32),weights]);
}
test("GGUF parser reads little-endian signed Q8_0, dimensions and fp16 scale",()=>{
  const bytes=fixture(),desc=inspectGGUF(bytes),tensor=desc.tensors[0];
  assert.equal(desc.version,3);assert.equal(desc.alignment,32);
  assert.deepEqual(tensor.dimensions,[32,2]);assert.equal(tensor.byteLength,68);
  assert.equal(tensor.byteOffset%32,0);
  const matrix=extractQ8Matrix(bytes,tensor);matrix.input.fill(1);
  assert.deepEqual([...matrix.scales],[.5,1]);assert.equal(matrix.packed[0],0xffffffff);assert.equal(matrix.packed[8],0x80808080);
  assert.deepEqual([...q8Reference(matrix)],[-16,-4096]);
  assert.equal(halfToFloat(1),2**-24);assert.equal(halfToFloat(0xbc00),-1);assert.equal(halfToFloat(0x7c00),Infinity);assert.ok(Number.isNaN(halfToFloat(0x7e00)));
  assert.throws(()=>inspectGGUF(bytes.subarray(0,bytes.length-1)),/越界/);
  const bad=Buffer.from(bytes);bad.writeUInt32LE(2,4);assert.throws(()=>inspectGGUF(bad),/GGUF v3/);
  assert.throws(()=>extractQ8Matrix(bytes,{...tensor,type:0}),/Q8_0/);
});
test("GPU comparison accepts numerical tolerance and rejects wrong, nonfinite or truncated outputs",()=>{
  const ref=Float32Array.of(-1,2,3);
  assert.ok(compareQ8Output(Float32Array.of(-1,2.00001,3),ref).relativeL2<1e-4);
  assert.throws(()=>compareQ8Output(Float32Array.of(-1,2,4),ref),/一致性失败/);
  assert.throws(()=>compareQ8Output(Float32Array.of(NaN,2,3),ref),/非有限值/);
  assert.throws(()=>compareQ8Output(Float32Array.of(1),ref),/维度/);
});
