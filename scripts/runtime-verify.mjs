import {readFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import path from "node:path";
import {MODEL_REVISION,RUNTIME_VERSION} from "../src/model.js";
export async function validateRuntimeFiles(dir){
  let manifest;
  try{manifest=JSON.parse(await readFile(path.join(dir,"manifest.json"),"utf8"));}
  catch{throw Error("缺少实际编译的 NeuTTS WASM 组件，请先运行 npm run chrome:prepare");}
  if(manifest.runtimeVersion!==RUNTIME_VERSION||manifest.modelRevision!==MODEL_REVISION||manifest.backend!=="wasm"||!/^[a-f0-9]{64}$/.test(manifest.identity))throw Error("WASM manifest 版本/指纹无效");
  const hash=createHash("sha256");
  const required=["neutts.data","neutts.mjs","neutts.wasm"];
  const names=manifest.files??required;
  if(!Array.isArray(names)||new Set(names).size!==names.length||required.some(n=>!names.includes(n))||names.some(n=>!/^neutts\.(mjs|wasm|data|worker\.(mjs|js))$/.test(n)))throw Error("运行组件文件清单无效");
  if(manifest.variant!==undefined&&(!["single","pthread"].includes(manifest.variant)||manifest.maxThreads!==(manifest.variant==="pthread"?4:1)))throw Error("运行组件线程配置无效");
  for(const name of [...names].sort()){
    const bytes=await readFile(path.join(dir,name));
    if(!bytes.length)throw Error("运行组件为空："+name);
    if(name==="neutts.wasm"&&!WebAssembly.validate(bytes))throw Error("生成文件不是有效 WebAssembly 模块");
    hash.update(name);hash.update(bytes);
  }
  if(hash.digest("hex")!==manifest.identity)throw Error("运行组件文件指纹不匹配");
  return manifest;
}
