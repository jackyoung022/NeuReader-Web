// Shared strict checks for a real synthesized sample, never a mock generator.
export function validateChinesePCM(data,backend="wasm"){
  if(data?.cacheHit!==false||data?.metrics?.backend!==backend||data?.metrics?.language!=="zh")throw Error("未获得本次真实中文推理结果");
  const pcm=data.pcm,rate=data.sampleRate;
  if(!(pcm instanceof Float32Array)||rate!==24000||pcm.length<rate/2||pcm.length>rate*31)throw Error("PCM 格式或音频时长异常");
  let power=0,peak=0,nonzero=0;
  for(const sample of pcm){if(!Number.isFinite(sample))throw Error("PCM 包含 NaN/Infinity");const amplitude=Math.abs(sample);peak=Math.max(peak,amplitude);power+=sample*sample;if(amplitude>1e-4)nonzero++;}
  const rms=Math.sqrt(power/pcm.length);
  if(rms<.0001||peak>4||nonzero<pcm.length*.01)throw Error("生成音频静音或数值异常");
  const m=data.metrics;
  if(backend==="webgpu"&&(m.adapter?.isFallbackAdapter!==false||!Array.isArray(m.fragments)||!m.fragments.length||m.fragments.some(f=>f.eos!==true||f.flowFrames<=0)))throw Error("WebGPU 中文生成缺少完整硬件 GPU 证据");
  if(!Number.isFinite(m.firstMs)||m.firstMs<0||!Number.isFinite(m.totalMs)||m.firstMs>m.totalMs||m.totalMs<=0)throw Error("合成计时异常");
  if(Math.abs(m.seconds-pcm.length/rate)>.01||Math.abs(m.rtf-m.totalMs/1000/m.seconds)>.01)throw Error("推理结果时长或 RTF 与 PCM 不一致");
  if(!Array.isArray(data.timings)||!Number.isInteger(m.rawWordCount)||m.rawWordCount<0)throw Error("实际中文合成缺少时间戳信息");
  return {samples:pcm.length,sampleRate:rate,seconds:pcm.length/rate,rms,peak,alignedRanges:data.timings.length,rawWordCount:m.rawWordCount,firstMs:m.firstMs,totalMs:m.totalMs,rtf:m.rtf};
}
