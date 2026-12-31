import {readFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import path from "node:path";
import {validateFrontendManifest,FRONTEND_FILES} from "../src/frontend-bridge.js";
export async function validateFrontendFiles(dir){
  let m;try{m=validateFrontendManifest(JSON.parse(await readFile(path.join(dir,"manifest.json"),"utf8")));}catch(error){throw Error("前处理组件无效；运行 npm run frontend:build："+error.message);}
  const hash=createHash("sha256");
  for(const name of FRONTEND_FILES){const bytes=await readFile(path.join(dir,name));if(!bytes.length||(name==="frontend.wasm"&&!WebAssembly.validate(bytes)))throw Error("前处理 WASM 文件无效："+name);hash.update(name);hash.update(bytes);}
  if(hash.digest("hex")!==m.identity)throw Error("前处理组件指纹不匹配");return m;
}
