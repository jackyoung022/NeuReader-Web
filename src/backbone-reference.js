// Independent full-sequence Mini 1 transformer reference. It does not implement
// text frontend, voice conditioning, autoregressive KV cache, flow head or decoder.
import {inspectGGUF,extractF32Tensor,extractQ8Matrix} from "./gguf-inspect.js";
import {q8Reference} from "./webgpu-probe.js";
import {roundHalf} from "./half.js";
const keys=["d","heads","layers","ffn","z_dim","table_size","loop.a","loop.b","loop.n","loop.use","loop.mode"];
export const BACKBONE_FILE="neutts-backbone-q8_0.gguf",BACKBONE_TOKENS=8;
export function buildSchedule(layers,loop){
  if(!Number.isInteger(layers)||layers<1||layers>32)throw Error("非法主干层数");
  if(!loop)return Array.from({length:layers},(_,block)=>({block,pass:-1}));
  const {a,b,n,use,mode}=loop;
  if(![a,b,n,use].every(Number.isInteger)||a<0||a>=b||b>layers||n<1||n>8||use<0||use>n||!["range","each"].includes(mode))throw Error("非法主干循环配置");
  const apps=[];const push=(start,end,pass)=>{for(let block=start;block<end;block++)apps.push({block,pass});};
  if(mode==="range"){push(0,b,-1);for(let p=0;p<use;p++)push(a,b,p);push(b,layers,-1);}
  else for(let i=0;i<layers;i++){push(i,i+1,-1);if(i>=a&&i<b)for(let p=0;p<use;p++)push(i,i+1,(i-a)*n+p);}
  return apps;
}
export function loadBackbone(bytes){
  const {metadata,tensors}=inspectGGUF(bytes,{metadataKeys:["general.architecture",...keys.map(k=>"minitts."+k)]});
  const m=k=>metadata["minitts."+k],d=m("d"),heads=m("heads"),layers=m("layers"),ffn=m("ffn"),zdim=m("z_dim"),table=m("table_size");
  if(metadata["general.architecture"]!=="minitts"||d!==512||heads!==8||layers!==9||ffn!==2048||zdim!==128||!Number.isInteger(table)||table<=BACKBONE_TOKENS)throw Error("不匹配已固定的 Mini 1 主干结构");
  const loop=m("loop.a")===undefined?null:{a:m("loop.a"),b:m("loop.b"),n:m("loop.n"),use:m("loop.use"),mode:m("loop.mode")};
  const schedule=buildSchedule(layers,loop),byName=new Map(tensors.map(t=>[t.name,t]));
  function tensor(name,dims,type){const t=byName.get(name);if(!t||t.type!==type||t.dimensions.length!==dims.length||t.dimensions.some((v,i)=>v!==dims[i]))throw Error("不匹配模型权重："+name);return t;}
  const vec=name=>extractF32Tensor(bytes,tensor(name,[d],0));
  const f32=(name,cols,rows)=>extractF32Tensor(bytes,tensor(name,[cols,rows],0));
  const q8=(name,cols,rows)=>extractQ8Matrix(bytes,tensor(name,[cols,rows],8));
  const blocks=Array.from({length:layers},(_,i)=>{const p="blocks."+i+".";return {ln1w:vec(p+"ln1.weight"),ln1b:vec(p+"ln1.bias"),ln2w:vec(p+"ln2.weight"),ln2b:vec(p+"ln2.bias"),qkv:q8(p+"qkv.weight",d,d*3),o:q8(p+"o.weight",d,d),w1:q8(p+"w1.weight",d,ffn),w2:q8(p+"w2.weight",ffn,d)};});
  const gates=loop?extractF32Tensor(bytes,tensor("loop_gate",[loop.mode==="range"?loop.n:loop.n*(loop.b-loop.a)],0)):new Float32Array(0);
  // The fixed revision has no loop embedding. Do not silently ignore one.
  if(byName.has("loop_emb"))throw Error("该实验尚未支持 loop_emb");
  const embeddings=f32("emb.weight",d,table),tokenIds=Array.from({length:BACKBONE_TOKENS},(_,i)=>i+1);
  const input=new Float32Array(tokenIds.length*d);
  for(let i=0;i<tokenIds.length;i++)input.set(embeddings.subarray(tokenIds[i]*d,(tokenIds[i]+1)*d),i*d);
  return {d,heads,layers,ffn,zdim,table,loop,schedule,blocks,gates,lnw:vec("ln.weight"),lnb:vec("ln.bias"),zproj:f32("zproj.weight",d,zdim),tokenIds,input};
}
export function layerNorm(x,w,b,d){const y=new Float32Array(x.length);for(let t=0;t<x.length/d;t++){const base=t*d;let mean=0,varSum=0;for(let j=0;j<d;j++)mean+=x[base+j];mean/=d;for(let j=0;j<d;j++)varSum+=(x[base+j]-mean)**2;const inv=1/Math.sqrt(varSum/d+1e-5);for(let j=0;j<d;j++)y[base+j]=(x[base+j]-mean)*inv*w[j]+b[j];}return y;}
export function projectQ8(matrix,x){const out=new Float32Array(x.length/matrix.cols*matrix.rows);for(let t=0;t<x.length/matrix.cols;t++)out.set(q8Reference({...matrix,input:x.subarray(t*matrix.cols,(t+1)*matrix.cols)}),t*matrix.rows);return out;}
export function projectF32(weights,x,cols,rows){const out=new Float32Array(x.length/cols*rows);for(let t=0;t<x.length/cols;t++)for(let r=0;r<rows;r++){let s=0;for(let j=0;j<cols;j++)s+=weights[r*cols+j]*x[t*cols+j];out[t*rows+r]=s;}return out;}
export function causalAttention(qkv,d,heads,{halfKV=false,window=Infinity}={}){
  const n=qkv.length/(3*d),dh=d/heads,qk=new Float32Array(n*2*d),out=new Float32Array(n*d);
  // Official ops::rope rotates paired first/second half (not interleaved).
  for(let t=0;t<n;t++)for(let h=0;h<2*heads;h++)for(let j=0;j<dh/2;j++){const a=t*3*d+h*dh+j,b=t*2*d+h*dh+j,angle=t/10000**(2*j/dh),c=Math.cos(angle),s=Math.sin(angle),u=qkv[a],v=qkv[a+dh/2];qk[b]=u*c-v*s;qk[b+dh/2]=u*s+v*c;}
  if(halfKV){for(let t=0;t<n;t++)for(let j=0;j<d;j++){qk[t*2*d+d+j]=roundHalf(qk[t*2*d+d+j]);}}
  for(let t=0;t<n;t++)for(let h=0;h<heads;h++){
    const scores=new Float64Array(t+1),first=Math.max(0,t-window+1);let max=-Infinity;
    for(let k=first;k<=t;k++){let s=0;for(let j=0;j<dh;j++)s+=qk[t*2*d+h*dh+j]*qk[k*2*d+d+h*dh+j];scores[k]=s/Math.sqrt(dh);max=Math.max(max,scores[k]);}
    let sum=0;for(let k=first;k<=t;k++){scores[k]=Math.exp(scores[k]-max);sum+=scores[k];}
    for(let j=0;j<dh;j++){let s=0;for(let k=first;k<=t;k++)s+=scores[k]/sum*(halfKV?roundHalf(qkv[k*3*d+2*d+h*dh+j]):qkv[k*3*d+2*d+h*dh+j]);out[t*d+h*dh+j]=s;}
  }
  return out;
}
const add=(a,b)=>Float32Array.from(a,(v,i)=>v+b[i]);
export const gelu=x=>x/(1+Math.exp(-2*Math.sqrt(2/Math.PI)*(x+0.044715*x*x*x)));
export function backboneCPU(model,input=model.input,{halfKV=false}={}){
  const {d,heads,zdim,schedule,blocks,gates}=model;if(!input.length||input.length%d)throw Error("主干输入维度错误");
  let x=input,x0=null;const checkpoints=[];
  for(let i=0;i<schedule.length;i++){
    const {block,pass}=schedule[i],B=blocks[block];
    if(pass>=0&&(i===0||schedule[i-1].pass!==pass))x0=x;
    const qkv=projectQ8(B.qkv,layerNorm(x,B.ln1w,B.ln1b,d));
    x=add(x,projectQ8(B.o,causalAttention(qkv,d,heads,{halfKV})));
    const f=projectQ8(B.w1,layerNorm(x,B.ln2w,B.ln2b,d)).map(gelu);
    x=add(x,projectQ8(B.w2,f));
    if(pass>=0&&(i===schedule.length-1||schedule[i+1].pass!==pass))x=Float32Array.from(x,(v,j)=>x0[j]+(v-x0[j])*gates[pass]);
    checkpoints.push(x);
  }
  const z=projectF32(model.zproj,layerNorm(x,model.lnw,model.lnb,d),d,zdim);
  return {checkpoints,z};
}
export function compareBackbone(actual,expected,tolerance=5e-4){
  if(actual.length!==expected.length||!actual.length)throw Error("前向输出维度不一致");
  let maxError=0,maxRef=0,err=0,ref=0;for(let i=0;i<actual.length;i++){const a=actual[i],b=expected[i];if(!Number.isFinite(a)||!Number.isFinite(b))throw Error("主干输出非有限值");maxError=Math.max(maxError,Math.abs(a-b));maxRef=Math.max(maxRef,Math.abs(b));err+=(a-b)**2;ref+=b*b;}
  const relativeL2=Math.sqrt(err/Math.max(ref,1e-20)),limit=tolerance*(1+maxRef);
  if(maxError>limit||relativeL2>tolerance)throw Error("主干计算一致性失败：max="+maxError+"，L2="+relativeL2);
  return {maxError,maxRef,relativeL2,limit};
}
