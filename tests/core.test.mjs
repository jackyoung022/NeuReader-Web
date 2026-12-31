import test from "node:test";
import assert from "node:assert/strict";
import {deflateRawSync} from "node:zlib";
import {ZipBook,resolveZip,palmDecode,mobiPayload,openEbook,rasterCover} from "../src/ebook.js";
import {splitText,prepareBook,progress,nextPosition,language,timeLabel} from "../src/reading.js";
function zip(name,content,{declared=content.length,flags=0}={}){
  const title=Buffer.from(name),packed=deflateRawSync(content);
  const local=Buffer.alloc(30);local.writeUInt32LE(0x04034b50);local.writeUInt16LE(flags,6);local.writeUInt16LE(8,8);local.writeUInt32LE(packed.length,18);local.writeUInt32LE(declared,22);local.writeUInt16LE(title.length,26);
  const central=Buffer.alloc(46);central.writeUInt32LE(0x02014b50);central.writeUInt16LE(flags,8);central.writeUInt16LE(8,10);central.writeUInt32LE(packed.length,20);central.writeUInt32LE(declared,24);central.writeUInt16LE(title.length,28);
  const end=Buffer.alloc(22);end.writeUInt32LE(0x06054b50);end.writeUInt16LE(1,8);end.writeUInt16LE(1,10);end.writeUInt32LE(central.length+title.length,12);end.writeUInt32LE(local.length+title.length+packed.length,16);
  return Buffer.concat([local,title,packed,central,title,end]);
}
test("ZIP browser deflate, traversal, bounded output and encrypted rejection",async()=>{
  const data=Buffer.from("这是 EPUB 测试文本。");
  const b=new ZipBook(zip("OPS/chapter.xhtml",data));
  assert.equal(await b.text("OPS/chapter.xhtml"),data.toString());
  assert.equal(resolveZip("OPS/book.opf","../Text/chapter%201.xhtml#part"),"Text/chapter 1.xhtml");
  assert.equal(resolveZip("OPS/book.opf","../../escape"),null);
  assert.equal(resolveZip("OPS/book.opf","https://example.com"),null);
  await assert.rejects(new ZipBook(zip("text",data,{declared:2})).read("text"),/安全限制/);
  await assert.rejects(new ZipBook(zip("text",data,{flags:1})).read("text"),/加密/);
});
test("PalmDOC browser decoding",()=>{
  assert.deepEqual([...palmDecode(Uint8Array.from([65,66,67,0xc1]))],[65,66,67,32,65]);
  assert.throws(()=>palmDecode(Uint8Array.from([3,65])),/越界/);
});
test("MOBI payload, rejects DRM",()=>{
  const html=Buffer.from("<p>Hello reader.</p>");
  const pdb=Buffer.alloc(94),h=Buffer.alloc(100);
  pdb.write("BOOKMOBI",60);pdb.writeUInt16BE(2,76);pdb.writeUInt32BE(94,78);pdb.writeUInt32BE(194,86);
  h.writeUInt16BE(1,0);h.writeUInt32BE(html.length,4);h.writeUInt16BE(1,8);h.write("MOBI",16);h.writeUInt32BE(84,20);h.writeUInt32BE(65001,28);h.writeUInt32BE(6,36);
  assert.equal(mobiPayload(Buffer.concat([pdb,h,html])).html,html.toString());
  h.writeUInt16BE(2,12);assert.throws(()=>mobiPayload(Buffer.concat([pdb,h,html])),/DRM/);
});
test("TXT import and markdown headings",async()=>{
  const src=new TextEncoder().encode("# Chapter one\nHello, reader.\n# Chapter two\nA new chapter.");
  const book=await openEbook(src,"md",{filename:"Example.md"});
  assert.equal(book.title,"Example");assert.equal(book.chapters.length,2);assert.equal(book.chapters[0].title,"Chapter one");
  assert.equal(book.chapters[1].blocks[1].text,"A new chapter.");
  assert.equal((await openEbook(new TextEncoder().encode("中文文字"),"txt",{filename:"中文.txt"})).chapters[0].blocks[0].text,"中文文字");
});
test("segment length and complete book progress",()=>{
  const parts=splitText("你好。世界！"+("hello ".repeat(80)));
  assert.equal(parts[0],"你好。");assert.ok(parts.every(x=>x.length<=110));assert.equal(language("Hello"),"en-US");
  const book=prepareBook({chapters:[{blocks:[{text:"One. Two.",kind:"p"}]},{blocks:[{text:"第三章。",kind:"p"}]}]});
  assert.equal(book.all.length,3);assert.equal(book.all[2].chapter,1);
  assert.equal(progress(book,0).percent,0);
  assert.equal(progress(book,2,1).percent,100);assert.equal(nextPosition(book,2,1),2);
  assert.equal(timeLabel(3660),"1 小时 1 分钟");
});
test("only bounded raster covers",()=>{
  assert.equal(rasterCover(Uint8Array.from([0,1,2,3,4,5,6,7,8,9,10,11])),null);
  assert.match(rasterCover(Uint8Array.from([137,80,78,71,13,10,26,10,0,0,0,0])),/^data:image\/png;base64,/);
});
