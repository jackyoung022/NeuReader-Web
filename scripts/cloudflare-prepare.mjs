// Stage only the fixed, verified weights and redistributable license notices.
import {mkdir, readFile, writeFile, cp, readdir, stat} from "node:fs/promises";
import {createHash} from "node:crypto";
import path from "node:path";
import {MODEL_ASSETS,MODEL_REVISION,MODEL_ID,MODEL_MIRROR_BASE} from "../src/model.js";
const prefix="neutts-mini-1/"+MODEL_REVISION;
const dest="build/cloudflare/r2/"+prefix;
const license=await readFile("public/licenses/neutts/LICENSE","utf8");
if(!license.includes("NeuTTS Open License v1.1"))throw Error("Missing fixed model license");
const sha=b=>createHash("sha256").update(b).digest("hex");
for(const [name,asset] of Object.entries(MODEL_ASSETS)){
  const bytes=await readFile(path.join(process.env.NEUTTS_MODEL_DIR||"model",name));
  if(bytes.length!==asset.size||bytes.subarray(0,4).toString()!=="GGUF"||sha(bytes)!==asset.sha)throw Error("Invalid weight: "+name);
  await mkdir(dest,{recursive:true});
  await writeFile(path.join(dest,name),bytes);
}
for(const [source,target] of [
  ["public/licenses/neutts/LICENSE","LICENSE"],
  ["public/licenses/neutts/THIRD_PARTY_NOTICES.md","THIRD_PARTY_NOTICES.md"],
  ["public/licenses/neutts/neutts","neutts"],
  ["public/licenses/neutts/runtime","runtime"],
  ["public/licenses/Apache-2.0.txt","Apache-2.0.txt"],
  ["public/licenses/NOTICE.md","NOTICE.md"],
  ["public/licenses/MIT.txt","MIT.txt"],
  ["public/licenses/neutts/LICENSE","neutts/LICENSE"],
  ["public/licenses/neutts/THIRD_PARTY_NOTICES.md","neutts/THIRD_PARTY_NOTICES.md"],
  ["public/licenses/neutts/neutts","neutts/neutts"],
  ["public/licenses/neutts/runtime","neutts/runtime"]
]) await cp(source,path.join(dest,target),{recursive:true});
const manifest={model:MODEL_ID,revision:MODEL_REVISION,license:"NeuTTS Open License v1.1",licenseURL:MODEL_MIRROR_BASE+"LICENSE",noticesURL:MODEL_MIRROR_BASE+"NOTICE.md",thirdPartyNoticesURL:MODEL_MIRROR_BASE+"THIRD_PARTY_NOTICES.md",assets:Object.fromEntries(Object.entries(MODEL_ASSETS).map(([name,a])=>[name,{...a,url:MODEL_MIRROR_BASE+name}]))};
await writeFile(path.join(dest,"manifest.json"),JSON.stringify(manifest,null,2)+"\n");
// Pages has a 25 MiB per-file ceiling. Reject weights and oversize files.
async function verify(dir){
  for(const e of await readdir(dir,{withFileTypes:true})){
    const p=path.join(dir,e.name);
    if(e.isDirectory())await verify(p);
    else if(e.isFile()){if(/\.gguf$/i.test(e.name)||(await stat(p)).size>25*1024*1024)throw Error("Pages asset cannot be deployed: "+p);}
  }
}
for(const p of ["dist/neutts-runtime/manifest.json","dist/neutts-runtime-mt/manifest.json","dist/neutts-frontend/manifest.json","dist/_headers","dist/licenses/index.html"])await stat(p);
await verify("dist");
console.log("Verified model weights and Pages assets; R2 directory: "+dest);
