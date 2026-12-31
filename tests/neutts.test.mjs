import test from "node:test";
import assert from "node:assert/strict";
import {MODEL_ASSETS,MODEL_BYTES,MODEL_REVISION,voiceFor,modelURL,validateAsset} from "../src/model.js";
import {alignTimings,timingAt} from "../src/timing.js";
import {pcm16,wavBlob} from "../src/wav.js";
import {searchBook,extractChapter} from "../src/assistant.js";
import {prepareBook} from "../src/reading.js";
import {NeuralSpeech} from "../src/engines.js";
import {readFile} from "node:fs/promises";
test("only pinned official Mini 1 voices and model assets",async()=>{
  assert.equal(MODEL_BYTES,78536544);
  assert.equal(MODEL_REVISION.length,40);
  for(const [name,asset] of Object.entries(MODEL_ASSETS)){
    assert.match(asset.sha,/^[a-f0-9]{64}$/);
    assert.match(modelURL(name),/^https:\/\/huggingface.co\/neuphonic\/neutts-mini-1\/resolve\/[a-f0-9]{40}\//);
    await assert.rejects(validateAsset(name,new Blob(["GGUF"])),/大小/);
  }
  assert.deepEqual(voiceFor("你好","oscar"),{language:"zh",voice:"mei"});
  assert.deepEqual(voiceFor("Hello","wei"),{language:"en",voice:"amelia"});
  assert.deepEqual(voiceFor("你好","hao"),{language:"zh",voice:"hao"});
  assert.throws(()=>voiceFor("日本語です",""),/仅支持/);
});
test("native pinyin punctuation and tiny negative start align safely",()=>{
  const ranges=alignTimings("你𠀀好。",[
    {text:"ni3",start:-5e-17,end:.2},{text:"he1",start:.2,end:.4},{text:"hao3.",start:.4,end:.6}
  ],.61);
  assert.deepEqual(ranges.map(({at,len})=>[at,len]),[[0,1],[1,2],[3,1]]);
  assert.equal(ranges[0].start,0);
  assert.equal(timingAt(ranges,.25).at,1);
  assert.equal(timingAt(ranges,.61),null);
});
test("literal word alignment and uncertain text fail closed",()=>{
  assert.deepEqual(alignTimings("Hello, world!",[
    {text:"Hello,",start:0,end:.3},{text:"world!",start:.4,end:.7}
  ],.8).map(({at,len})=>[at,len]),[[0,5],[7,5]]);
  assert.deepEqual(alignTimings("第12页",[{text:"di4",start:0,end:.1}],.3),[]);
  assert.deepEqual(alignTimings("你好",[{text:"ni3",start:0,end:.3}],.3),[]);
  assert.deepEqual(alignTimings("Hello",[{text:"world",start:0,end:.3}],.3),[]);
  assert.deepEqual(alignTimings("Hello",[{text:"Hello",start:-1,end:.3}],.3),[]);
});
test("WAV is valid mono 24kHz signed PCM and preserves amplitudes",async()=>{
  const chunk=pcm16(Float32Array.from([-1,0,1,.5]));
  const blob=wavBlob([chunk]);assert.equal(blob.type,"audio/wav");
  const b=Buffer.from(await blob.arrayBuffer());
  assert.equal(b.toString("ascii",0,4),"RIFF");assert.equal(b.readUInt32LE(4),b.length-8);
  assert.equal(b.readUInt16LE(22),1);assert.equal(b.readUInt32LE(24),24000);
  assert.equal(b.readUInt32LE(40),8);assert.deepEqual([b.readInt16LE(44),b.readInt16LE(46),b.readInt16LE(48),b.readInt16LE(50)],[-32768,0,32767,16384]);
});
test("extractive assistant returns only actual book items",()=>{
  const book=prepareBook({chapters:[{title:"阅读",blocks:[{text:"在安静的书房阅读。今天的阳光非常明亮。我们喜欢阅读和思考。",kind:"p"}]},{title:"其他",blocks:[{text:"春天的花开了。",kind:"p"}]}]});
  const hits=searchBook(book,"阅读");assert.equal(hits.length,2);assert.ok(hits.every(i=>book.all.includes(i)));
  assert.deepEqual(searchBook(book,"航空发动机"),[]);
  assert.ok(extractChapter(book.chapters[0]).every(i=>book.all.includes(i)));
});
test("engine refuses GPU mode if browser lacks WebGPU before worker",async()=>{
  await assert.rejects(new NeuralSpeech().initialize("webgpu"),/不支持 WebGPU/);
});
test("browser controls, dependency-free project and PWA manifest are consistent",async()=>{
  const html=await readFile(new URL("../index.html",import.meta.url),"utf8"),app=await readFile(new URL("../src/app.js",import.meta.url),"utf8");
  const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(x=>x[1]);
  assert.equal(new Set(ids).size,ids.length);
  for(const match of app.matchAll(/\$\("([a-z-]+)"\)/g))assert.ok(ids.includes(match[1]),"Missing DOM id "+match[1]);
  const manifest=JSON.parse(await readFile(new URL("../public/manifest.webmanifest",import.meta.url),"utf8"));
  assert.equal(manifest.display,"standalone");
  for(const icon of manifest.icons){const png=await readFile(new URL("../public/"+icon.src,import.meta.url));assert.equal(png.readUInt32BE(16),Number(icon.sizes.split("x")[0]));}
  const pkg=JSON.parse(await readFile(new URL("../package.json",import.meta.url),"utf8"));
  assert.deepEqual(pkg.dependencies,undefined);
  assert.doesNotMatch(html+app,/speechSynthesis|LocalSpeech|kokoro/i);
});

test("production downloads the immutable R2 model before the official fallback",async()=>{
  const {modelURLs,MODEL_MIRROR_BASE}=await import("../src/model.js");
  for(const name of Object.keys(MODEL_ASSETS)){
    assert.deepEqual(modelURLs(name,"reader.jackyra.com"),[MODEL_MIRROR_BASE+name,modelURL(name)]);
    assert.deepEqual(modelURLs(name,"neureader-web.pages.dev"),[MODEL_MIRROR_BASE+name,modelURL(name)]);
    assert.deepEqual(modelURLs(name,"localhost"),[modelURL(name)]);
  }
});

test("Cloudflare-compatible canonical license URL is used",async()=>{
  const html=await readFile(new URL("../index.html",import.meta.url),"utf8");
  const build=await readFile(new URL("../scripts/build.mjs",import.meta.url),"utf8");
  assert.match(html,/href="\.\/licenses\/"/);
  assert.match(build,/JSON\.stringify\(\["\.\/","\.\/licenses\/",\.\.\.shell\]\)/);
});
