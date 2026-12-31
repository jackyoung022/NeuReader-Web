// Keep baseline, pthread and opt-in GPU builds separate; no silent backend fallback.
import {validateFrontendManifest} from "./frontend-bridge.js";
import {webgpuRuntimeIdentity,GPU_READER_VERSION} from "./webgpu-reader-config.js";
export const RUNTIME_MODES=Object.freeze({
  webgpu:Object.freeze({device:"webgpu",directory:"neutts-frontend",variant:"frontend",threads:0}),
  wasm:Object.freeze({device:"wasm",directory:"neutts-runtime",variant:"single",threads:1}),
  "wasm-mt2":Object.freeze({device:"wasm-mt2",directory:"neutts-runtime-mt",variant:"pthread",threads:2}),
  "wasm-mt4":Object.freeze({device:"wasm-mt4",directory:"neutts-runtime-mt",variant:"pthread",threads:4})
});
export function runtimeMode(device="wasm"){
  if(!Object.hasOwn(RUNTIME_MODES,device))throw Error("未知推理后端");
  return RUNTIME_MODES[device];
}
export function supportsThreads(scope=globalThis){return scope.crossOriginIsolated===true&&typeof scope.SharedArrayBuffer==="function";}
export function validateModeManifest(m,mode,version,revision){
  if(!m||m.runtimeVersion!==version||m.modelRevision!==revision||m.backend!=="wasm"||!/^[a-f0-9]{64}$/.test(m.identity)||
    (m.variant??"single")!==mode.variant||(m.maxThreads??1)<mode.threads)throw Error("运行组件版本或线程配置不匹配，请重新构建");
  return m;
}
export async function fetchModeManifest(mode,version,revision,{signal}={}){
  const response=await fetch(new URL("../"+mode.directory+"/manifest.json",import.meta.url),{signal});
  if(!response.ok)throw Error("缺少 "+mode.directory+" 运行组件");
  const manifest=await response.json();
  if(mode.device==="webgpu"){
    const frontend=validateFrontendManifest(manifest);
    return {identity:await webgpuRuntimeIdentity(frontend.identity),frontendIdentity:frontend.identity,backend:"webgpu",device:mode.device,threads:0,readerVersion:GPU_READER_VERSION,runtimeVersion:version,modelRevision:revision};
  }
  return validateModeManifest(manifest,mode,version,revision);
}

// Prefer 4 threads on capable desktop-class logical CPU counts, 2 on modest
// devices; this is a capability heuristic, never a measured RTF claim.
export function recommendedMode({single,multi,gpu=false,cores=0,preferred}={}){
  const available=device=>device==="webgpu"?gpu:device==="wasm"?single:["wasm-mt2","wasm-mt4"].includes(device)&&multi;
  if(available(preferred))return preferred;
  if(multi&&cores>=8)return "wasm-mt4";
  if(multi&&cores>=4)return "wasm-mt2";
  return single?"wasm":multi?"wasm-mt2":gpu?"webgpu":"wasm";
}
