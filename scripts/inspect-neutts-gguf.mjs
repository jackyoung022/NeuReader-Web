// Local offline inventory and CPU reference of real authorized Mini 1 weights.
import {readFile,mkdir,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import path from "node:path";
import {homedir} from "node:os";
import {existsSync} from "node:fs";
import {MODEL_ASSETS,MODEL_REVISION} from "../src/model.js";
import {inspectGGUF,extractQ8Matrix} from "../src/gguf-inspect.js";
import {MODEL_Q8_TARGETS,q8Reference} from "../src/webgpu-probe.js";
const local=path.resolve("model"),root=process.env.NEUTTS_NATIVE_MODEL||(Object.keys(MODEL_ASSETS).every(n=>existsSync(path.join(local,n)))?local:path.join(process.env.HF_HUB_CACHE||path.join(process.env.HF_HOME||path.join(homedir(),".cache/huggingface"),"hub"),"models--neuphonic--neutts-mini-1","snapshots",MODEL_REVISION));
const inventory=[],results=[];
for(const [file,expected] of Object.entries(MODEL_ASSETS)){
  const bytes=await readFile(path.join(root,file));
  if(bytes.length!==expected.size||createHash("sha256").update(bytes).digest("hex")!==expected.sha)throw Error("不匹配官方模型快照："+file);
  const info=inspectGGUF(bytes),q8=info.tensors.filter(t=>t.type===8&&t.dimensions.length===2);inventory.push({file,tensorCount:info.tensorCount,q8Matrices:q8.length});
  for(const {name} of MODEL_Q8_TARGETS.filter(t=>t.file===file)){
    const descriptor=q8.find(t=>t.name===name);if(!descriptor)throw Error("找不到目标张量："+name);
    const matrix=extractQ8Matrix(bytes,descriptor),start=performance.now(),output=q8Reference(matrix),cpuReferenceMs=performance.now()-start;
    if(!output.every(Number.isFinite)||!output.some(x=>x!==0))throw Error("CPU 参考无效："+name);
    results.push({file,tensor:name,rows:matrix.rows,cols:matrix.cols,rawBytes:descriptor.byteLength,outputRMS:Math.sqrt(output.reduce((n,x)=>n+x*x,0)/output.length),outputPeak:Math.max(...output.map(Math.abs)),cpuReferenceMs});
  }
}
const report={status:"pass",kind:"real-gguf-cpu-reference",modelInference:false,modelRevision:MODEL_REVISION,inventory,results,testedAt:new Date().toISOString()};
await mkdir("build/webgpu",{recursive:true});await writeFile("build/webgpu/gguf-cpu-reference.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));
