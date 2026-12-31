// Optional browser probes must not hold up audio selection or reader startup.
// Browsers can leave GPU and storage promises pending indefinitely, especially
// after a mobile WebView resumes. Timeout results never mutate the UI later.
export async function boundedCheck(check,ms=5000){
  const controller=new AbortController();let timer;
  const operation=Promise.resolve().then(()=>check(controller.signal)).then(value=>({state:"ok",value}),error=>({state:"error",error}));
  const deadline=new Promise(resolve=>{timer=setTimeout(()=>{resolve({state:"timeout"});controller.abort();},ms);});
  try{return await Promise.race([operation,deadline]);}finally{clearTimeout(timer);}
}
export function audioOutputLabel(platform){
  return platform==="ios"?"原生媒体播放":platform==="android"?"Web Audio · 移动缓冲":"Web Audio";
}
export async function checkDeviceCapabilities({nav=globalThis.navigator,isolated=false,readManifest,timeoutMs=5000,onCPU=()=>{},onAdapter=()=>{},onGPU=()=>{}}={}){
  const manifest=device=>boundedCheck(signal=>readManifest(device,signal),timeoutMs);
  const single=manifest("wasm"),multi=isolated?manifest("wasm-mt4"):Promise.resolve({state:"unsupported"});
  // CPU checks and GPU checks proceed independently. A GPU adapter request
  // should never delay WASM, and only one adapter is requested per probe.
  const cpu=Promise.all([single,multi]).then(([single,multi])=>{const result={single,multi,isolated};onCPU(result);return result;});
  const adapter=(nav?.gpu?boundedCheck(()=>nav.gpu.requestAdapter({powerPreference:"high-performance"}),timeoutMs):Promise.resolve({state:"unsupported"})).then(result=>{onAdapter(result);return result;});
  const frontend=nav?.gpu?manifest("webgpu"):Promise.resolve({state:"unsupported"});
  const gpu=Promise.all([adapter,frontend]).then(([adapter,frontend])=>{
    const available=adapter.state==="ok"&&!!adapter.value&&(adapter.value.info?.isFallbackAdapter??adapter.value.isFallbackAdapter)===false&&frontend.state==="ok";
    const result={adapter,frontend,available};onGPU(result);return result;
  });
  return Promise.all([cpu,gpu]);
}
