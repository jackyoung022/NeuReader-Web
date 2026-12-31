// Browser port of NeuReader's bounded, inert ebook parser.
class Bytes extends Uint8Array {
  static from(value){return new Bytes(value);}
  static concat(parts){const out=new Bytes(parts.reduce((n,p)=>n+p.length,0));let at=0;for(const p of parts){out.set(p,at);at+=p.length;}return out;}
  get view(){return new DataView(this.buffer,this.byteOffset,this.byteLength);}
  readUInt32LE(i){return this.view.getUint32(i,true)}
  readUInt16LE(i){return this.view.getUint16(i,true)}
  readUInt32BE(i){return this.view.getUint32(i,false)}
  readUInt16BE(i){return this.view.getUint16(i,false)}
  equals(other){return this.length===other.length&&this.every((b,i)=>b===other[i]);}
  toString(encoding="utf8",from=0,to=this.length){
    const b=this.subarray(from,to);
    if(encoding==="base64"){let str="";for(let i=0;i<b.length;i+=8192)str+=String.fromCharCode(...b.subarray(i,i+8192));return btoa(str);}
    return new TextDecoder(encoding==="ascii"?"windows-1252":"utf-8").decode(b);
  }
}
async function inflate(bytes,expected){
  if(typeof DecompressionStream==="undefined")fail("浏览器不支持 EPUB 解压，请使用新版 Chrome 或 Edge");
  const reader=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
  const parts=[];let total=0;
  try{while(true){const {done,value}=await reader.read();if(done)break;total+=value.length;if(total>expected||total>MAX_ENTRY)fail("EPUB 解压超过安全限制");parts.push(value);}}
  finally{await reader.cancel().catch(()=>{});reader.releaseLock();}
  return Bytes.concat(parts);
}
const MAX_BOOK=100*1024*1024,MAX_ENTRY=16*1024*1024,MAX_TEXT=50*1024*1024;
const toBuffer=b=>b instanceof Bytes?b:Bytes.from(b);
const fail=message=>{throw new Error(message);};

class ZipBook {
  constructor(bytes){
    this.data=toBuffer(bytes);
    if(this.data.length>MAX_BOOK)fail("图书文件过大（当前上限 100 MB）");
    const d=this.data;let e=-1;
    for(let i=d.length-22;i>=Math.max(0,d.length-65557);i--){
      if(d.readUInt32LE(i)===0x06054b50 && i+22+d.readUInt16LE(i+20)===d.length){e=i;break;}
    }
    if(e<0)fail("不是有效的 EPUB ZIP 文件");
    if(d.readUInt16LE(e+4)||d.readUInt16LE(e+6))fail("不支持分卷 ZIP");
    const count=d.readUInt16LE(e+10),size=d.readUInt32LE(e+12),offset=d.readUInt32LE(e+16);
    if(count===65535||count>16000||offset+size>e)fail("不支持 ZIP64 或异常目录");
    this.entries=new Map();let p=offset;
    for(let i=0;i<count;i++){
      if(p+46>e||d.readUInt32LE(p)!==0x02014b50)fail("EPUB ZIP 目录损坏");
      const flags=d.readUInt16LE(p+8),method=d.readUInt16LE(p+10),compressed=d.readUInt32LE(p+20),uncompressed=d.readUInt32LE(p+24);
      const n=d.readUInt16LE(p+28),extra=d.readUInt16LE(p+30),comment=d.readUInt16LE(p+32),local=d.readUInt32LE(p+42);
      if(p+46+n+extra+comment>e)fail("EPUB ZIP 目录长度错误");
      const name=d.toString("utf8",p+46,p+46+n);
      if(!name.includes("\\")&&!name.startsWith("/")&&!name.split("/").includes("..")&&!this.entries.has(name))
        this.entries.set(name,{flags,method,compressed,uncompressed,local});
      p+=46+n+extra+comment;
    }
  }
  async read(name){
    const e=this.entries.get(name);if(!e)fail("EPUB 缺少文件："+name);
    if(e.flags&1)fail("不支持加密或 DRM 保护的 ZIP 内容");
    if(e.uncompressed>MAX_ENTRY||e.compressed>MAX_BOOK)fail("章节超过安全大小限制");
    const d=this.data,p=e.local;
    if(p+30>d.length||d.readUInt32LE(p)!==0x04034b50)fail("ZIP 本地条目损坏");
    const start=p+30+d.readUInt16LE(p+26)+d.readUInt16LE(p+28),end=start+e.compressed;
    if(end>d.length)fail("ZIP 条目越界");
    let out;
    if(e.method===0)out=d.subarray(start,end);
    else if(e.method===8)out=await inflate(d.subarray(start,end),e.uncompressed);
    else fail("不支持该 EPUB 压缩方式");
    if(out.length!==e.uncompressed)fail("ZIP 条目长度不匹配");
    return out;
  }
  async text(name){return (await this.read(name)).toString("utf8");}
}
function resolveZip(base,href){
  const clean=String(href||"").split("#")[0].split("?")[0];
  if(!clean||/^[a-z][a-z0-9+.-]*:|^\/|\\/i.test(clean))return null;
  let decoded;try{decoded=decodeURIComponent(clean);}catch{return null;}
  if(decoded.includes("\\")||decoded.startsWith("/"))return null;
  const parts=String(base).split("/").slice(0,-1);for(const part of decoded.split("/")){if(part==="."||part==="")continue;if(part===".."){if(!parts.length)return null;parts.pop();}else parts.push(part);}return parts.join("/");
}
function xmlDocument(text,parser){
  const doc=parser.parseFromString(text.replace(/<!DOCTYPE[^>]*>/gi,""),"application/xml");
  if([...doc.getElementsByTagName("*")].some(e=>e.localName==="parsererror"))fail("EPUB XML 结构无法解析");
  return doc;
}
const elements=(doc,name)=>Array.from(doc.getElementsByTagName("*")).filter(e=>e.localName===name);
// Parse in an inert template, never insert external ebook HTML into live DOM.
function htmlBlocks(html,document){
  const t=document.createElement("template");t.innerHTML=html;
  const root=t.content.querySelector("body")||t.content;
  const blocks=[];let buffer="";
  const flush=(kind="p")=>{let text=buffer.replace(/\u00a0/g," ").replace(/[\t\r\n ]+/g," ").trim();buffer="";if(text)blocks.push({kind,text});};
  const skip=new Set(["SCRIPT","STYLE","HEAD","TITLE","NOSCRIPT","SVG","MATH","IMG","VIDEO","AUDIO","IFRAME","OBJECT","EMBED","LINK","META","FORM","BUTTON"]);
  const boundary=new Set(["P","LI","DIV","SECTION","ARTICLE","ASIDE","BLOCKQUOTE","DT","DD","TD","TH","PRE","HR","MBP:PAGEBREAK"]);
  function walk(node){
    if(node.nodeType===3){buffer+=node.textContent;return;}
    if(node.nodeType!==1)return;
    const tag=node.tagName.toUpperCase();if(skip.has(tag))return;
    if(tag==="BR"){buffer+=" ";return;}
    if(/^H[1-6]$/.test(tag)){
      flush();buffer=node.textContent||"";flush("h");return;
    }
    const edge=boundary.has(tag);if(edge)flush();
    for(const child of node.childNodes)walk(child);
    if(edge)flush();
  }
  for(const child of root.childNodes)walk(child);
  flush();return blocks;
}
function titleOf(blocks,fallback){const heading=blocks.find(b=>b.kind==="h");return ((heading?.text||blocks.find(b=>b.text.length<70)?.text||fallback).slice(0,90));}
function rasterCover(bytes){
  if(!bytes||bytes.length<12||bytes.length>2*1024*1024)return null;
  bytes=toBuffer(bytes);
  let type;
  if(bytes[0]===0xff&&bytes[1]===0xd8&&bytes[2]===0xff)type='jpeg';
  else if(bytes.subarray(0,8).equals(Bytes.from([137,80,78,71,13,10,26,10])))type='png';
  else if(/^GIF8[79]a$/.test(bytes.toString('ascii',0,6)))type='gif';
  else if(bytes.toString('ascii',0,4)==='RIFF'&&bytes.toString('ascii',8,12)==='WEBP')type='webp';
  return type?`data:image/${type};base64,${bytes.toString('base64')}`:null;
}
async function epubCover(zip,doc,manifest){
  const id=elements(doc,'meta').find(e=>e.getAttribute('name')==='cover')?.getAttribute('content');
  const item=[...manifest.values()].find(e=>e.properties.split(/\s+/).includes('cover-image'))||manifest.get(id);
  try{return item?.href?rasterCover(await zip.read(item.href)):null;}catch{return null;}
}
function mobiCover(bytes){
  const d=toBuffer(bytes);if(d.length>MAX_BOOK||d.length<86||d.toString('ascii',60,68)!=='BOOKMOBI')return null;
  const count=d.readUInt16BE(76);if(count<2||78+count*8>d.length)return null;
  const offset=i=>i===count?d.length:d.readUInt32BE(78+i*8),h=d.subarray(offset(0),offset(1));
  if(h.length<132||h.readUInt16BE(12)||h.toString('ascii',16,20)!=='MOBI')return null;
  const first=h.readUInt32BE(108),exth=16+h.readUInt32BE(20);if(exth+12>h.length||h.toString('ascii',exth,exth+4)!=='EXTH')return null;
  let p=exth+12;const end=Math.min(h.length,exth+h.readUInt32BE(exth+4)),n=h.readUInt32BE(exth+8);let cover;
  for(let i=0;i<n&&p+8<=end;i++){const type=h.readUInt32BE(p),size=h.readUInt32BE(p+4);if(size<8||p+size>end)break;if(type===201&&size>=12){cover=h.readUInt32BE(p+8);break;}p+=size;}
  const i=first+cover;if(!Number.isSafeInteger(i)||i<1||i>=count||offset(i)>=offset(i+1)||offset(i+1)>d.length)return null;return rasterCover(d.subarray(offset(i),offset(i+1)));
}
async function openEpub(bytes,env){
  const zip=new ZipBook(bytes),parser=new env.DOMParser();
  // Reject protected content instead of trying to remove DRM; font-only obfuscation is harmless to plain text.
  if(zip.entries.has("META-INF/encryption.xml")){
    const enc=xmlDocument(await zip.text("META-INF/encryption.xml"),parser);
    for(const method of elements(enc,"EncryptionMethod")){
      const algorithm=method.getAttribute("Algorithm")||"";
      if(!/^(http:\/\/www\.idpf\.org\/2008\/embedding|http:\/\/ns\.adobe\.com\/pdf\/enc#RC)$/.test(algorithm))fail("不支持 DRM 加密图书");
    }
  }
  const container=xmlDocument(await zip.text("META-INF/container.xml"),parser);
  const opf=elements(container,"rootfile")[0]?.getAttribute("full-path");
  if(!opf||!zip.entries.has(opf))fail("EPUB 缺少 OPF 目录文件");
  const doc=xmlDocument(await zip.text(opf),parser),title=elements(doc,"title")[0]?.textContent?.trim()||"EPUB 图书";
  const author=elements(doc,"creator")[0]?.textContent?.trim()||"";
  const manifest=new Map(elements(doc,"item").map(i=>[i.getAttribute("id"),{href:resolveZip(opf,i.getAttribute("href")),type:i.getAttribute("media-type"),properties:i.getAttribute("properties")||""}]));
  const refs=elements(doc,"itemref"),chapters=[];let total=0;
  for(const ref of refs){
    if(ref.getAttribute("linear")==="no")continue;
    const item=manifest.get(ref.getAttribute("idref"));
    if(!item?.href||!zip.entries.has(item.href)||!/^application\/xhtml\+xml$|^text\/html$/i.test(item.type||""))continue;
    total+=zip.entries.get(item.href).uncompressed;if(total>MAX_TEXT)fail("EPUB 正文超过安全大小限制");
    const blocks=htmlBlocks(await zip.text(item.href),env.document);
    if(!blocks.length)continue;
    chapters.push({id:item.href,title:titleOf(blocks,"第 "+(chapters.length+1)+" 章"),blocks});
  }
  if(!chapters.length)fail("该 EPUB 没有可朗读正文（可能是扫描/固定版式图书）");
  return {format:"EPUB",title,author,chapters,cover:await epubCover(zip,doc,manifest)};
}

function palmDecode(data,max=65536){
  const d=toBuffer(data),out=[];
  for(let i=0;i<d.length;i++){
    let c=d[i];
    if(c===0||(c>=9&&c<=127))out.push(c);
    else if(c<=8){
      if(i+c>=d.length)fail("PalmDOC 字面量越界");
      for(let k=0;k<c;k++)out.push(d[++i]);
    }else if(c>=192)out.push(32,c^128);
    else{
      if(++i>=d.length)fail("PalmDOC 回溯越界");
      const v=(c<<8)|d[i],distance=(v>>3)&0x7ff,len=(v&7)+3;
      if(!distance||distance>out.length)fail("PalmDOC 回溯距离错误");
      for(let j=0;j<len;j++)out.push(out[out.length-distance]);
    }
    if(out.length>max)fail("MOBI 记录解压过大");
  }
  return Bytes.from(out);
}
function stripMobiExtras(record,flags){
  let end=record.length;
  for(let f=flags>>1;f;f>>=1){
    if(!(f&1))continue;
    let value=0,shift=0,found=false;
    for(let i=end-1;i>=Math.max(0,end-4);i--){
      const b=record[i];value|=(b&0x7f)<<shift;shift+=7;
      if(b&0x80){found=true;break;}
    }
    if(!found||value<1||value>end)fail("MOBI 记录尾部数据无效");
    end-=value;
  }
  if((flags&1)&&end){const size=(record[end-1]&3)+1;if(size>end)fail("MOBI UTF-8 尾部越界");end-=size;}
  return record.subarray(0,end);
}
function mobiPayload(bytes){
  const d=toBuffer(bytes);if(d.length>MAX_BOOK||d.length<86)fail("MOBI 文件无效或过大");
  if(d.toString("ascii",60,68)!=="BOOKMOBI")fail("该文件不是支持的 Mobipocket 图书");
  const count=d.readUInt16BE(76);if(count<2||78+count*8>d.length)fail("MOBI 记录目录无效");
  const offsets=[];for(let i=0;i<count;i++){
    const o=d.readUInt32BE(78+i*8);if(o<78+count*8||o>=d.length||(i&&o<=offsets[i-1]))fail("MOBI 记录位置无效");
    offsets.push(o);
  }offsets.push(d.length);
  const h=d.subarray(offsets[0],offsets[1]);if(h.length<40||h.toString("ascii",16,20)!=="MOBI")fail("MOBI 头部无效");
  const compression=h.readUInt16BE(0),size=h.readUInt32BE(4),records=h.readUInt16BE(8),encrypted=h.readUInt16BE(12);
  const headerLength=h.readUInt32BE(20),encoding=h.readUInt32BE(28),version=h.readUInt32BE(36);
  if(encrypted)fail("该 MOBI 有 DRM，不支持解密");
  if(version>=8)fail("暂不支持 KF8/AZW3；请使用已授权的无 DRM EPUB 版本");
  if(compression!==1&&compression!==2)fail("暂不支持 HUFF/CDIC 压缩 MOBI");
  if(size>MAX_TEXT||records<1||records>=count)fail("MOBI 正文大小或记录数无效");
  const flags=headerLength>=0xe4&&h.length>=0xf4?h.readUInt16BE(0xf2):0;
  const parts=[];let total=0;
  for(let i=1;i<=records;i++){
    const raw=stripMobiExtras(d.subarray(offsets[i],offsets[i+1]),flags);
    const data=compression===2?palmDecode(raw):raw;
    total+=data.length;if(total>MAX_TEXT)fail("MOBI 解压后的正文过大");parts.push(data);
  }
  if(total<size)fail("MOBI 正文解压不完整");
  const decoder=new TextDecoder(encoding===65001?"utf-8":encoding===1252?"windows-1252":"utf-8");
  const html=decoder.decode(Bytes.concat(parts).subarray(0,size));
  let title="MOBI 图书";
  if(h.length>=92){const o=h.readUInt32BE(84),n=h.readUInt32BE(88);if(o+n<=h.length&&n>0&&n<2048)title=decoder.decode(h.subarray(o,o+n)).trim()||title;}
  return {html,title};
}
function openMobi(bytes,env){
  const {html,title}=mobiPayload(bytes);
  const sections=html.split(/<mbp:pagebreak\b[^>]*\/?\s*>/gi),chapters=[];
  for(const section of sections){
    let blocks=htmlBlocks(section,env.document);if(!blocks.length)continue;
    // Some MOBI editions have no real semantic spine: use page breaks/major headings,
    // and cap very long chapters at a readable size without discarding text.
    let group=[],chars=0;
    const flush=()=>{if(group.length){chapters.push({id:"mobi-"+chapters.length,title:titleOf(group,"第 "+(chapters.length+1)+" 节"),blocks:group});group=[];chars=0;}};
    for(const block of blocks){
      if(group.length&&(chars>12000||(block.kind==="h"&&chars>1000)))flush();
      group.push(block);chars+=block.text.length;
    }flush();
  }
  if(!chapters.length)fail("MOBI 没有可朗读的正文");
  return {format:"MOBI",title,author:"",chapters,cover:mobiCover(bytes)};
}
async function openEbook(bytes,extension,env){
  const ext=extension.toLowerCase();if(ext==="epub")return openEpub(bytes,env);if(ext==="mobi")return openMobi(bytes,env);
  if(ext==="txt"||ext==="md"){if(bytes.byteLength>MAX_TEXT)fail("正文超过安全限制");let text=new TextDecoder("utf-8").decode(bytes);
    if(text.includes("\uFFFD")){try{text=new TextDecoder("gb18030",{fatal:true}).decode(bytes);}catch{}}
    if(ext==="md")text=text.replace(/^\uFEFF?---[ \t]*\r?\n[\s\S]*?\r?\n---[ \t]*$/m,"").replace(/^`{3,}[^\n]*\n[\s\S]*?^`{3,}\s*$/gm,"").replace(/!\[[^\]]*\]\([^)]*\)/g,"").replace(/\[([^\]]+)\]\([^)]*\)/g,"$1");
    const chapters=[];let blocks=[],size=0;const title=(env.filename||"图书").replace(/\.[^.]+$/,"");
    const flush=()=>{if(blocks.length){chapters.push({id:"text-"+chapters.length,title:titleOf(blocks,"第 "+(chapters.length+1)+" 节"),blocks});blocks=[];size=0;}};
    for(let line of text.split(/\r?\n/)){line=line.trim();if(!line)continue;const heading=ext==="md"&&/^#{1,6}\s/.test(line);if(heading||size>10000)flush();line=line.replace(/^#{1,6}\s+/,"");for(let i=0;i<line.length;i+=12000){const piece=line.slice(i,i+12000);blocks.push({kind:heading?"h":"p",text:piece});size+=piece.length;if(size>10000)flush();}}
    flush();if(!chapters.length)fail("文件没有可阅读文字");return {format:ext.toUpperCase(),title,author:"",chapters,cover:null};
  }fail("暂不支持该图书文件格式");
}
export {ZipBook,resolveZip,palmDecode,stripMobiExtras,mobiPayload,openEpub,openMobi,openEbook,htmlBlocks,rasterCover,mobiCover};
