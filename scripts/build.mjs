import {mkdir,cp,readdir,readFile,writeFile,rm} from "node:fs/promises";
import {createHash} from "node:crypto";
import path from "node:path";
const out="dist";
await rm(out,{recursive:true,force:true});await mkdir(out,{recursive:true});
for(const name of ["index.html","chrome-smoke.html","update.html","styles.css","src"])await cp(name,path.join(out,name),{recursive:true});
for(const name of await readdir("public"))if(!name.startsWith("."))await cp(path.join("public",name),path.join(out,name),{recursive:true});
async function walk(dir,base=""){
  const files=[];
  for(const e of await readdir(dir,{withFileTypes:true})){
    const p=base+e.name;if(e.isDirectory())files.push(...await walk(path.join(dir,e.name),p+"/"));else if(e.isFile())files.push(p);
  }
  return files.sort();
}
const files=await walk(out);
if(files.some(f=>/\.gguf$/i.test(f)))throw Error("构建中发现模型权重；请勿随站点分发");
const hash=createHash("sha256");
for(const name of files){hash.update(name);hash.update(await readFile(path.join(out,name)));}
const version=hash.digest("hex").slice(0,20);
const shell=files.filter(f=>!["_headers","_redirects","index.html","chrome-smoke.html","update.html","licenses/index.html"].includes(f)&&!/^neutts-(?:runtime(?:-mt)?|frontend)\//.test(f)).map(f=>"./"+f);
const runtime=files.filter(f=>/^neutts-(?:runtime(?:-mt)?|frontend)\//.test(f)).map(f=>"./"+f);
await writeFile(path.join(out,"sw.js"),`// Generated from actual build content; do not hand-edit.
const VERSION="neureader-web-${version}", SHELL=${JSON.stringify(["./","./licenses/",...shell])}, RUNTIME=${JSON.stringify(runtime)};
const scope=self.registration.scope;
const urls=new Set(SHELL.map(p=>new URL(p,scope).href));
const runtimeUrls=new Set(RUNTIME.map(p=>new URL(p,scope).href));
self.addEventListener("install",event=>event.waitUntil(caches.open(VERSION).then(c=>c.addAll(SHELL))));
self.addEventListener("message",event=>{if(event.data?.type==="ACTIVATE_UPDATE")event.waitUntil(self.skipWaiting());});
self.addEventListener("activate",event=>event.waitUntil((async()=>{
  for(const key of await caches.keys())if(key.startsWith("neureader-web-")&&key!==VERSION)await caches.delete(key);
  await self.clients.claim();
})()));
self.addEventListener("fetch",event=>{
  const request=event.request,url=new URL(request.url);
  if(request.method!=="GET"||url.origin!==self.location.origin)return;
  if(request.mode==="navigate"&&(url.pathname===new URL("./",scope).pathname||url.pathname===new URL("./index.html",scope).pathname)){
    event.respondWith((async()=>{const cache=await caches.open(VERSION);return (await cache.match(new URL("./",scope).href))||fetch(request);})());return;
  }
  if(!urls.has(url.href)&&!runtimeUrls.has(url.href))return;
  event.respondWith((async()=>{
    const cache=await caches.open(VERSION),hit=await cache.match(request);if(hit)return hit;
    const response=await fetch(request);if(response.ok)await cache.put(request,response.clone()).catch(()=>{});
    return response;
  })());
});
`);
console.log("Production static build: dist/ · PWA "+version+" · "+shell.length+" shell assets · "+runtime.length+" runtime assets");
