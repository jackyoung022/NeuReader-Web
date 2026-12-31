// Mini 1 flow-matching acoustic head, transcribed from the pinned official
// runtime mathematical graph. No text/voice guidance or decoder in this probe.
import {inspectGGUF,extractF32Tensor,extractQ8Matrix} from "./gguf-inspect.js";
import {projectF32,projectQ8,compareBackbone} from "./backbone-reference.js";
export const FLOW_TOLERANCE=0.002;
const silu=v=>v/(1+Math.exp(-v)),add=(a,b)=>Float32Array.from(a,(v,i)=>v+b[i]);
function affine(m,x){const y=m.q8?projectQ8(m.q8,x):projectF32(m.w,x,m.cols,m.rows);return y.map((v,i)=>v+m.b[i%m.rows]);}
function norm(x,w=null,b=null){
  let mean=0,v=0;for(const a of x)mean+=a;mean/=x.length;for(const a of x)v+=(a-mean)**2;
  const scale=1/Math.sqrt(v/x.length+1e-6);return Float32Array.from(x,(a,i)=>(a-mean)*scale*(w?.[i]??1)+(b?.[i]??0));
}
function mod(x,a){const w=x.length;return Float32Array.from(x,(v,i)=>v*(1+a[w+i])+a[i]);}
export function loadFlowModel(bytes){
  const keys=["xdim","z_dim","head_depth","head_width","settings.steps"],{metadata,tensors}=inspectGGUF(bytes,{metadataKeys:keys.map(k=>"minitts."+k)}),m=k=>metadata["minitts."+k],X=m("xdim"),Z=m("z_dim"),W=m("head_width"),depth=m("head_depth"),S=m("settings.steps");
  if(X!==96||Z!==128||W!==512||depth!==4||S!==4)throw Error("Mini 1 flow head 配置不匹配");
  const byName=new Map(tensors.map(t=>[t.name,t]));
  function tensor(name,dims,type){const t=byName.get(name);if(!t||t.type!==type||t.dimensions.length!==dims.length||t.dimensions.some((v,i)=>v!==dims[i]))throw Error("Flow head 权重不匹配："+name);return t;}
  const vec=(n,d)=>extractF32Tensor(bytes,tensor(n,[d],0));
  function linear(name,cols,rows,q=false){const t=tensor(name+".weight",[cols,rows],q?8:0);return {cols,rows,b:vec(name+".bias",rows),...(q?{q8:extractQ8Matrix(bytes,t)}:{w:extractF32Tensor(bytes,t)})};}
  const blocks=Array.from({length:depth},(_,i)=>{const p="head.blocks."+i+".";return {lnw:vec(p+"ln.weight",W),lnb:vec(p+"ln.bias",W),ada:linear(p+"ada.1",W,3*W,true),mlp0:linear(p+"mlp.0",W,W,true),mlp2:linear(p+"mlp.2",W,W,true)};});
  const freq=vec("head.times.0.freq",128),time0=linear("head.times.0.mlp.0",256,W),time2=linear("head.times.0.mlp.2",W,W),alpha=vec("head.times.0.mlp.3.alpha",W);
  // Official compute_time_emb: cos/sin, SiLU, affine, sample std
  // (denominator W-1), then multiply uncentered h2 by alpha / std.
  const time=[];
  for(let s=0;s<S;s++){const t=s/S,phase=new Float32Array(2*freq.length);for(let j=0;j<freq.length;j++){const a=Math.fround(t*freq[j]);phase[j]=Math.cos(a);phase[j+freq.length]=Math.sin(a);}
    const h=affine(time2,affine(time0,phase).map(silu)),mean=h.reduce((n,v)=>n+v,0)/W,variance=h.reduce((n,v)=>n+(v-mean)**2,0)/(W-1),den=Math.sqrt(variance+1e-5);
    time.push(h.map((v,i)=>v*alpha[i]/den));
  }
  return {X,Z,W,depth,S,time,blocks,cond:linear("head.cond",Z,W),inp:linear("head.inp",X,W),fada:linear("head.fada.1",W,2*W,true),out:linear("head.out",W,X)};
}
export function flowCPU(model,z,noise){
  if(z.length!==model.Z||noise.length!==model.X||!z.every(Number.isFinite)||!noise.every(Number.isFinite))throw Error("Flow head 输入无效");
  const {W,S,blocks}=model,cz=affine(model.cond,z),velocities=[],frames=[];let x=noise;
  for(let i=0;i<S;i++){
    const sy=add(model.time[i],cz).map(silu),f=affine(model.fada,sy);
    let h=affine(model.inp,x);
    for(const B of blocks){const a=affine(B.ada,sy),t=affine(B.mlp2,affine(B.mlp0,mod(norm(h,B.lnw,B.lnb),a)).map(silu));h=Float32Array.from(h,(v,j)=>v+a[2*W+j]*t[j]);}
    const v=affine(model.out,mod(norm(h),f));x=Float32Array.from(x,(a,j)=>a+v[j]/S);velocities.push(v);frames.push(x);
  }
  return {velocities,frames,latent:x};
}
export function fixedNoise(width,seed){
  // Deterministic Box-Muller samples for repeatable numerical acceptance only.
  let state=(seed>>>0)||1;const u=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return (state+.5)/4294967296;};
  const a=new Float32Array(width);for(let i=0;i<width;i+=2){const r=Math.sqrt(-2*Math.log(u())),theta=2*Math.PI*u();a[i]=r*Math.cos(theta);if(i+1<width)a[i+1]=r*Math.sin(theta);}return a;
}
export function compareFlow(gpu,cpu){
  return {steps:gpu.velocities.map((a,i)=>({velocity:compareBackbone(a,cpu.velocities[i],FLOW_TOLERANCE),frame:compareBackbone(gpu.frames[i],cpu.frames[i],FLOW_TOLERANCE)})),latent:compareBackbone(gpu.latent,cpu.latent,FLOW_TOLERANCE)};
}
