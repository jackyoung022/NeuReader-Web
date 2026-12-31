import {spawnSync} from "node:child_process";
import {existsSync} from "node:fs";
import path from "node:path";
const src=process.env.NEUTTS_SOURCE||"";
const tools=["emcc","emcmake","cmake"].map(name=>({name,available:spawnSync(name,["--version"],{stdio:"ignore"}).status===0}));
const checks={tools,source:!!src&&existsSync(path.join(src,"runtime/include/neutts.h")),data:!!process.env.NEUTTS_DATA&&existsSync(process.env.NEUTTS_DATA),voices:!!process.env.NEUTTS_VOICES&&existsSync(path.join(process.env.NEUTTS_VOICES,"voices.json")),licenses:!!process.env.NEUTTS_LICENSES&&existsSync(process.env.NEUTTS_LICENSES),wasmArtifact:existsSync("public/neutts-runtime/manifest.json")};
console.log(JSON.stringify(checks,null,2));
if(!tools.every(t=>t.available)||!checks.source||!checks.data||!checks.voices||!checks.licenses){console.log("WASM 移植构建条件不完整；未进行真实推理。详见 docs/wasm-port.md。");process.exitCode=1;}
