// Cross-compilation preparation: host icupkg makes the exact official trimmed
// ICU data package; target C/C++ compilation runs separately under emcc.
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {mkdir,readFile,writeFile,stat,rm,rename} from "node:fs/promises";
import path from "node:path";
import {existsSync} from "node:fs";
const source=process.env.NEUTTS_SOURCE;
if(!source)throw Error("Set NEUTTS_SOURCE to the official v2.0.1 checkout");
const root=path.resolve("build/vendor"),archive=path.join(root,"icu4c-78.3-sources.tgz"),icu=path.join(root,"icu-78.3");
const expected="3a2e7a47604ba702f345878308e6fefeca612ee895cf4a5f222e7955fabfe0c0";
const sha=async file=>createHash("sha256").update(await readFile(file)).digest("hex");
const run=(cmd,args)=>{const r=spawnSync(cmd,args,{stdio:"inherit"});if(r.status!==0)throw Error(`${cmd} failed (exit ${r.status??r.error?.code})`);};
await mkdir(root,{recursive:true});
if(!existsSync(archive)){
  const part=archive+".part";
  await rm(part,{force:true});
  run("curl",["--fail","--location","--retry","2","--proto","=https","--output",part,"https://github.com/unicode-org/icu/releases/download/release-78.3/icu4c-78.3-sources.tgz"]);
  if(await sha(part)!==expected){await rm(part,{force:true});throw Error("官方 ICU 78.3 下载校验失败");}
  await rename(part,archive);
}
if(await sha(archive)!==expected)throw Error("ICU 源码压缩包 SHA-256 不匹配");
const marker=path.join(icu,".neureader-sha256");
if(!existsSync(marker)||String(await readFile(marker,"utf8")).trim()!==expected){
  const stage=icu+".stage";
  await rm(stage,{recursive:true,force:true});await mkdir(stage,{recursive:true});
  run("tar",["-xzf",archive,"--strip-components","1","-C",stage]);
  if(!existsSync(path.join(stage,"source/common/sources.txt")))throw Error("ICU 压缩包目录结构不匹配");
  await writeFile(path.join(stage,".neureader-sha256"),expected+"\n");
  await rm(icu,{recursive:true,force:true});await rename(stage,icu);
}
const options=[process.env.ICUPKG,"/opt/homebrew/opt/icu4c@78/sbin/icupkg","/usr/local/opt/icu4c@78/sbin/icupkg","icupkg"].filter(Boolean);
const icupkg=options.find(cmd=>spawnSync(cmd,["-h"],{stdio:"ignore"}).error===undefined);
if(!icupkg)throw Error("缺少本机 ICU icupkg 工具。macOS 可使用 brew install icu4c@78，或设置 ICUPKG 为现成的工具路径。");
const data=path.resolve("build/icu-data");await mkdir(data,{recursive:true});
const list=path.resolve(source,"runtime/cmake/icu/data.lst"),items=path.join(data,"items"),dat=path.join(data,"icudt78l.dat");
if(!existsSync(list))throw Error("官方 ICU 精简数据清单缺失");
await rm(items,{recursive:true,force:true});await mkdir(items,{recursive:true});await rm(dat,{force:true});
run(icupkg,["-x",list,"-d",items,path.join(icu,"source/data/in/icudt78l.dat")]);
run(icupkg,["-tl","-a",list,"-s",items,"new",dat]);
const bytes=await readFile(dat);
if(bytes.length<10000||bytes.length>5*1024*1024)throw Error("ICU 精简数据大小异常");
// Upstream uses host-specific .incbin assembly. Emit a portable,
 // 16-byte-aligned C symbol instead, compiling the same bytes for wasm32.
let lines=['#include <stdint.h>','_Alignas(16) const uint8_t icudt78_dat[] = {'];
for(let i=0;i<bytes.length;i+=24)lines.push("  "+[...bytes.subarray(i,i+24)].map(b=>"0x"+b.toString(16).padStart(2,"0")).join(",")+",");
lines.push("};","");
await writeFile(path.join(data,"icudt78.c"),lines.join("\n"));
console.log("ICU 78.3 data ready:",bytes.length,"bytes; SHA-256",await sha(dat));
