export const MAX_WAV_BYTES=128*1024*1024;
export function pcm16(pcm){
  const out=new Uint8Array(pcm.length*2),view=new DataView(out.buffer);
  for(let i=0;i<pcm.length;i++){const v=Math.max(-1,Math.min(1,Number.isFinite(pcm[i])?pcm[i]:0));view.setInt16(i*2,Math.round(v<0?v*32768:v*32767),true);}
  return out;
}
export function wavBlob(chunks,sampleRate=24000){
  const bytes=chunks.reduce((n,c)=>n+c.byteLength,0);
  if(bytes>MAX_WAV_BYTES||bytes%2)throw Error("章节音频过大或无效，请分章导出");
  const header=new ArrayBuffer(44),v=new DataView(header);
  const str=(offset,value)=>{for(let i=0;i<value.length;i++)v.setUint8(offset+i,value.charCodeAt(i));};
  str(0,"RIFF");v.setUint32(4,36+bytes,true);str(8,"WAVE");str(12,"fmt ");v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,sampleRate,true);v.setUint32(28,sampleRate*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,"data");v.setUint32(40,bytes,true);
  return new Blob([header,...chunks],{type:"audio/wav"});
}

// Export-only intentional silence; raw PCM cache stays unchanged.
export function silence16(ms,sampleRate=24000){if(!Number.isFinite(ms)||ms<0||ms>10000||!Number.isInteger(sampleRate)||sampleRate<8000||sampleRate>96000)throw Error("无效 WAV 停顿");return new Uint8Array(Math.round(ms*sampleRate/1000)*2);}
