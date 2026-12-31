import {spawnSync} from "node:child_process";
import {mkdir,copyFile,readFile,writeFile,readdir,rm,rename,cp} from "node:fs/promises";
import path from "node:path";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import {validateFrontendFiles} from "./frontend-verify.mjs";
import {validateRuntimeFiles} from "./runtime-verify.mjs";
const threaded=process.argv.includes("--threads"),frontend=process.argv.includes("--frontend");
if(threaded&&frontend)throw Error("前处理模块只使用单线程");
const buildDir=threaded?"build/wasm-mt":"build/wasm";
const dest=frontend?"public/neutts-frontend":threaded?"public/neutts-runtime-mt":"public/neutts-runtime";
const stage=frontend?"public/.neutts-frontend-stage":threaded?"public/.neutts-runtime-mt-stage":"public/.neutts-runtime-stage";
const inputs=["NEUTTS_SOURCE","NEUTTS_DATA","NEUTTS_VOICES","NEUTTS_LICENSES"];
if(inputs.some(key=>!process.env[key]))throw Error("请设置 NEUTTS_SOURCE、NEUTTS_DATA、NEUTTS_VOICES、NEUTTS_LICENSES，参见 docs/wasm-port.md");
const run=(cmd,args)=>{const result=spawnSync(cmd,args,{stdio:"inherit"});if(result.status!==0)throw Error(cmd+" failed; upstream WASM port may require native dependency patches");};
const icuRoot=path.resolve(process.env.NEUTTS_ICU_SOURCE||"build/vendor/icu-78.3"),icuData=path.resolve(process.env.NEUTTS_ICU_DATA_C||"build/icu-data/icudt78.c");
if(!existsSync(path.join(icuRoot,"source/common/sources.txt"))||!existsSync(icuData))throw Error("先运行 node scripts/icu-prepare.mjs 准备 ICU 78.3");
// Upstream normaliser would unpack its Chinese table at configure time.
// Seed the authorized identical-version data to avoid archive/LFS dependencies.
await mkdir(path.join(buildDir,"neutts-data"),{recursive:true});
await copyFile(path.join(process.env.NEUTTS_DATA,"zh_g2p.bin"),path.join(buildDir,"neutts-data/zh_g2p.bin"));
run("emcmake",["cmake","-S","wasm","-B",buildDir,"-DCMAKE_BUILD_TYPE=Release","-DNEUREADER_PTHREADS="+(threaded?"ON":"OFF"),...(threaded&&existsSync("build/wasm/_deps/neutts_ggml-src/include/ggml.h")?["-DNEUTTS_GGML_DIR="+path.resolve("build/wasm/_deps/neutts_ggml-src")]:[]),"-DNEUTTS_ICU_SOURCE="+icuRoot,"-DNEUTTS_ICU_DATA_C="+icuData,...inputs.filter(k=>k!=="NEUTTS_LICENSES").map(key=>"-D"+key+"="+path.resolve(process.env[key]))]);
run("cmake",["--build",buildDir,"--target",frontend?"neutts_frontend":"neutts_web","--parallel",process.env.NEUTTS_BUILD_JOBS||"4"]);
await rm(stage,{recursive:true,force:true});await mkdir(stage,{recursive:true});
const names=frontend?["frontend.data","frontend.mjs","frontend.wasm"]:(await readdir(buildDir)).filter(n=>/^neutts\.(mjs|wasm|data|worker\.(mjs|js))$/.test(n)).sort();
if(!frontend&&(!names.includes("neutts.mjs")||!names.includes("neutts.wasm")||!names.includes("neutts.data")))throw Error("未生成完整的 WASM、JS 和语言数据");
const hash=createHash("sha256");
for(const name of names){const source=path.join(buildDir,name);hash.update(name);hash.update(await readFile(source));await copyFile(source,path.join(stage,name));}
await cp(path.resolve(process.env.NEUTTS_LICENSES),path.join(stage,"licenses"),{recursive:true});
await writeFile(path.join(stage,"manifest.json"),JSON.stringify({runtimeVersion:"2.0.1",modelRevision:"0d00c58515ae2063ef41a9781a64005a0bab6ed0",backend:"wasm",variant:frontend?"frontend":threaded?"pthread":"single",maxThreads:threaded?4:1,...(frontend?{frontendVersion:"2.0.1-frontend-v1"}:{}),files:names,identity:hash.digest("hex")},null,2));
if(frontend)await validateFrontendFiles(stage);else await validateRuntimeFiles(stage);
await rm(dest,{recursive:true,force:true});await rename(stage,dest);
console.log(frontend?"独立官方前处理 WASM 组件生成；现有生产 runtime 保持不变。":"WASM 实验组件生成；尚须浏览器真实中文/英文推理、性能及音质验收。");
