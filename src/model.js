// Same official Mini 1 snapshot used by the native NeuReader plugin.
// Production R2 distributes unmodified weights under the upstream model license.
import {get,put,remove,fingerprint} from "./storage.js";
export const MODEL_ID="neuphonic/neutts-mini-1";
export const MODEL_REVISION="0d00c58515ae2063ef41a9781a64005a0bab6ed0";
export const RUNTIME_VERSION="2.0.1";
export const MODEL_ASSETS=Object.freeze({
  "neutts-backbone-q8_0.gguf":{size:54083840,sha:"03385d49ed39ff33cb560cb996b4d687c2bd504d9f9cc4bc1e829ee6deb7c119"},
  "neutts-decoder-q8_0.gguf":{size:24452704,sha:"3d08dd4dc9ba827b15aa14dc6e3f84bf5fee78d72f4e70ceb204090025bdc72d"}
});
export const MODEL_BYTES=Object.values(MODEL_ASSETS).reduce((n,a)=>n+a.size,0);
export const VOICES={zh:["mei","wei","hao"],en:["amelia","oscar"]};
export function voiceFor(text,setting,chosenLanguage="auto"){
  if(chosenLanguage==="auto"&&/[\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(text))throw Error("当前浏览器资源仅支持中文与英文，请选择正确语言");
  const lang=chosenLanguage==="auto"?(/[\p{Script=Han}]/u.test(text)?"zh":"en"):chosenLanguage;
  if(!VOICES[lang])throw Error("当前浏览器移植仅准备中文和英文资源");
  return {language:lang,voice:VOICES[lang].includes(setting)?setting:VOICES[lang][0]};
}
const key=name=>MODEL_REVISION+"/"+name;
export const modelURL=name=>"https://huggingface.co/"+MODEL_ID+"/resolve/"+MODEL_REVISION+"/"+name;
export const MODEL_MIRROR_BASE="https://models.jackyra.com/neutts-mini-1/"+MODEL_REVISION+"/";
export function modelURLs(name,hostname=globalThis.location?.hostname){
  const production=hostname==="reader.jackyra.com"||hostname==="neureader-web.pages.dev";
  return production?[MODEL_MIRROR_BASE+name,modelURL(name)]:[modelURL(name)];
}
async function verifiedBytes(name,blob){
  const expected=MODEL_ASSETS[name];
  if(!expected||!(blob instanceof Blob)||blob.size!==expected.size)throw Error("模型文件名称或大小不匹配："+name);
  const buffer=await blob.arrayBuffer();
  if(new TextDecoder().decode(buffer.slice(0,4))!=="GGUF"||await fingerprint(buffer)!==expected.sha)throw Error("模型文件 SHA-256 校验失败："+name);
  return new Uint8Array(buffer);
}
export async function validateAsset(name,blob){await verifiedBytes(name,blob);return true;}
export async function saveAsset(name,blob,signal){
  await validateAsset(name,blob);
  signal?.throwIfAborted();
  try{await put("models",key(name),{blob,sha:MODEL_ASSETS[name].sha,at:Date.now()});}catch(e){if(e?.name==="QuotaExceededError")throw Error("浏览器存储空间不足，请释放站点存储空间再试");throw e;}
}
export async function modelStatus(){
  const files=await Promise.all(Object.entries(MODEL_ASSETS).map(async([name,a])=>{
    const record=await get("models",key(name));
    return {name,size:a.size,ready:record?.sha===a.sha&&record?.blob?.size===a.size};
  }));
  return {files,bytes:files.reduce((n,f)=>n+(f.ready?f.size:0),0),ready:files.every(f=>f.ready)};
}
export async function readModel(name){
  const record=await get("models",key(name));
  if(!record?.blob)throw Error("请先下载或导入完整的 NeuTTS Mini 1 模型");
  return verifiedBytes(name,record.blob);
}
export async function removeModels(){for(const name of Object.keys(MODEL_ASSETS))await remove("models",key(name));}
export async function downloadModels(options={}){
  // A second tab can use files committed by the first tab after it releases the lock.
  if(globalThis.navigator?.locks){
    return navigator.locks.request("neureader-download-"+MODEL_REVISION,{signal:options.signal},()=>downloadAssets(options));
  }
  return downloadAssets(options);
}
async function downloadAssets({signal,onProgress=()=>{}}){
  let done=0;
  for(const [name,asset] of Object.entries(MODEL_ASSETS)){
    signal?.throwIfAborted();
    const old=await get("models",key(name));
    if(old?.blob?.size===asset.size&&old.sha===asset.sha){
      try{await validateAsset(name,old.blob);done+=asset.size;onProgress(done,MODEL_BYTES,name);continue;}catch{}
    }
    let blob,lastError;
    for(const url of modelURLs(name)){
      signal?.throwIfAborted();
      const source=url.startsWith(MODEL_MIRROR_BASE)?"R2":"官方";
      onProgress(done,MODEL_BYTES,name+" · "+source);
      try{
        const response=await fetch(url,{signal,credentials:"omit",cache:"default",referrerPolicy:"no-referrer"});
        if(!response.ok||!response.body)throw Error("HTTP "+response.status);
        const reader=response.body.getReader();let bytes=0;const chunks=[];
        try{
          while(true){const {value,done:end}=await reader.read();if(end)break;bytes+=value.byteLength;
            if(bytes>asset.size)throw Error("下载超过模型预期大小");chunks.push(value);onProgress(done+bytes,MODEL_BYTES,name+" · "+source);}
          signal?.throwIfAborted();
          const candidate=new Blob(chunks);await validateAsset(name,candidate);blob=candidate;break;
        }finally{await reader.cancel().catch(()=>{});}
      }catch(e){signal?.throwIfAborted();lastError=e;}
    }
    if(!blob)throw Error("模型下载或完整性校验失败（"+(lastError?.message||"网络/CORS")+"）。可重试，或从官方页面下载后手动导入。");
    await saveAsset(name,blob,signal);done+=asset.size;
  }
  onProgress(MODEL_BYTES,MODEL_BYTES,"完成");
}
