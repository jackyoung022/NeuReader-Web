// Independent cold-state Mini 1 decoder, fixed revision. Exact F32 weight
// products (not native Q8 activation quantization / fast approximations).
import {inspectGGUF,extractF32Tensor,extractQ8Matrix} from "./gguf-inspect.js";
import {projectF32,projectQ8,causalAttention,compareBackbone} from "./backbone-reference.js";
export const DECODER_FILE="neutts-decoder-q8_0.gguf",DECODER_FRAMES=3,DECODER_TOLERANCE=.005;
const same=(a,b)=>Array.isArray(a)&&a.length===b.length&&a.every((v,i)=>v===b[i]);
function load(bytes,keys){
  const {metadata,tensors}=inspectGGUF(bytes,{metadataKeys:keys}),map=new Map(tensors.map(t=>[t.name,t]));
  function tensor(name,dims,type){const t=map.get(name);if(!t||t.type!==type||!same(t.dimensions,dims))throw Error("解码器张量不匹配："+name);return t;}
  return {metadata,f:(name,...dims)=>extractF32Tensor(bytes,tensor(name,dims,0)),q:(name,cols,rows)=>extractQ8Matrix(bytes,tensor(name,[cols,rows],8))};
}
export function loadDecoder(backboneBytes,decoderBytes){
  const fb=load(backboneBytes,["general.architecture","minitts.frames.k","minitts.frames.scale","minitts.post.tag","minitts.post.a","minitts.post.b"]),fm=fb.metadata;
  const {metadata,f,q}=load(decoderBytes,["general.architecture",...["d","dim","heads","ff","window","samples_per_frame","sample_rate","layers","ratios","widths","extra_res","c0"].map(k=>"minidec."+k)]);
  const m=k=>metadata["minidec."+k],X=96,d=512,heads=8,ff=1280,window=96,spf=1920,sr=24000,ratios=[8,6,5,4],widths=[256,128,64,32],extra=[2,2,2,2];
  const scale=fm["minitts.frames.scale"],postA=fm["minitts.post.a"],postB=fm["minitts.post.b"];
  if(fm["general.architecture"]!=="minitts"||fm["minitts.frames.k"]!==X||!(scale>0)||fm["minitts.post.tag"]!=="affH"||postA?.length!==X||postB?.length!==X||metadata["general.architecture"]!=="minidec"||m("d")!==d||m("dim")!==d||m("c0")!==d||m("heads")!==heads||m("ff")!==ff||m("window")!==window||m("samples_per_frame")!==spf||m("sample_rate")!==sr||m("layers")!==2||!same(m("ratios"),ratios)||!same(m("widths"),widths)||!same(m("extra_res"),extra))throw Error("不匹配固定 Mini 1 解码器结构");
  const snake=(p,c)=>({alpha:f(p+".alpha",c),inv:f(p+".inv",c)}),conv=(p,cin,cout,k,dil)=>({w:f(p+".weight",cin,cout,k),b:f(p+".bias",cout),cin,cout,k,dil});
  const stages=ratios.map((r,i)=>{const cin=i?widths[i-1]:d,cout=widths[i],mid=cout/2,p="st"+i;return {r,cin,cout,act:snake(p+".act",cin),w:f(p+".up.weight",cin,2*r*cout),b:f(p+".up.bias",cout),res:Array.from({length:extra[i]+1},(_,j)=>{const n=p+".res"+j;return {a1:snake(n+".a1",cout),c1:conv(n+".conv1",cout,mid,3,3**j),a2:snake(n+".a2",mid),w2:f(n+".conv2.weight",mid,cout),b2:f(n+".conv2.bias",cout)};})};});
  const layers=Array.from({length:2},(_,i)=>{const p="tf."+i+".";return {n1:f(p+"n1",d),n2:f(p+"n2",d),ls1:f(p+"ls1",d),ls2:f(p+"ls2",d),qkv:q(p+"qkv",d,d*3),o:q(p+"o",d,d),g:q(p+"w1g",d,ff),u:q(p+"w1u",d,ff),w2:q(p+"w2",ff,d)};});
  const std=f("norm.std",d);if(std.some(v=>v<=0))throw Error("解码器标准差无效");
  return {X,d,heads,ff,window,spf,sr,ratios,widths,scale,postA,postB,mean:fb.f("frames.mean",d),up:fb.f("frames.up_t",X,d),down:fb.f("frames.down_t",d,X),winv:f("latent.winv",d,d),rvq:f("latent.w_rvq",d,d),normMean:f("norm.mean",d),std,inp:q("inp.weight",d,d),inpBias:f("inp.bias",d),upW:f("up.weight",d,4),upBias:f("up.bias",d),layers,tfNorm:f("tf.norm",d),conv0:conv("conv0",d,d,3,1),stages,outAct:snake("out.act",32),out:conv("out.conv",32,1,7,1)};
}
export function decoderFrames(m,x){if(!(x instanceof Float32Array)||!x.length||x.length%m.X||x.length/m.X*2>m.window||!x.every(Number.isFinite))throw Error("解码器声学帧无效或超过冷启动窗口");return x.length/m.X;}
// Match the official voice warm-up: at most 72 original y frames for
// transformer context, then sufficient SEANet history for causal convolutions.
export function decoderLayout(m,x,warmY){
  if(warmY===undefined)return {generated:decoderFrames(m,x),warm:0,tail:0};
  if(!(x instanceof Float32Array)||!x.length||x.length%m.X||x.length/m.X>64||!x.every(Number.isFinite)||!(warmY instanceof Float32Array)||!warmY.length||warmY.length%m.d||warmY.length/m.d>72||!warmY.every(Number.isFinite))throw Error("预热解码帧无效或超出实验上限");
  let D=(m.conv0.k-1)*m.conv0.dil;
  for(const S of m.stages){D=(D+1)*S.r;for(const R of S.res)D+=(R.c1.k-1)*R.c1.dil;}
  D+=(m.out.k-1)*m.out.dil;
  const warm=warmY.length/m.d,tail=Math.min(warm,Math.ceil(2*(D/m.spf+1)));
  return {generated:x.length/m.X,warm,tail};
}
const channel=(a,b,fn)=>Float32Array.from(a,(v,i)=>fn(v,b[i%b.length]));
const add=(a,b)=>Float32Array.from(a,(v,i)=>v+b[i]);
const bias=(a,b)=>channel(a,b,(v,w)=>v+w);
export function rmsNorm(x,w){let y=new Float32Array(x.length),d=w.length;for(let t=0;t<x.length;t+=d){let sum=0;for(let c=0;c<d;c++)sum+=x[t+c]**2;const s=1/Math.sqrt(sum/d+1e-6);for(let c=0;c<d;c++)y[t+c]=x[t+c]*s*w[c];}return y;}
export function snakeCPU(x,{alpha,inv}){return Float32Array.from(x,(v,i)=>v+inv[i%inv.length]*Math.sin(alpha[i%alpha.length]*v)**2);}
export function causalConvCPU(x,{w,b,cin,cout,k,dil}){const n=x.length/cin,y=new Float32Array(n*cout);for(let t=0;t<n;t++)for(let o=0;o<cout;o++){let sum=b[o];for(let j=0;j<k;j++){const time=t-(k-1-j)*dil;if(time<0)continue;const wi=(j*cout+o)*cin,xi=time*cin;for(let c=0;c<cin;c++)sum+=w[wi+c]*x[xi+c];}y[t*cout+o]=sum;}return y;}
export function overlapCPU(z,b,r){const c=b.length,n=z.length/(2*r*c),y=new Float32Array(n*r*c);for(let t=0;t<n;t++)for(let i=0;i<r;i++)for(let j=0;j<c;j++)y[(t*r+i)*c+j]=z[(t*2*r+i)*c+j]+(t?z[((t-1)*2*r+r+i)*c+j]:0)+b[j];return y;}
export function decoderCPU(m,latents,{warmY}={}){
  const {generated,warm,tail}=decoderLayout(m,latents,warmY),n=generated+warm,{X,d,heads,ff}=m,checkpoints={};
  let y=bias(projectF32(m.up,latents.map(v=>v*m.scale),X,d),m.mean);
  const centered=channel(y,m.mean,(a,b)=>a-b),xp=projectF32(m.down,centered,d,X);
  const dx=Float32Array.from(xp,(v,i)=>m.postA[i%X]*v+m.postB[i%X]-v);
  y=add(y,projectF32(m.up,dx,X,d));checkpoints.frames=y;
  if(warm){const joined=new Float32Array(n*d);joined.set(warmY);joined.set(y,warm*d);y=joined;}
  const L=projectF32(m.rvq,projectF32(m.winv,y,d,d),d,d);
  const input=L.map((v,i)=>(v-m.normMean[i%d])/m.std[i%d]);checkpoints.input=input;
  let x=bias(projectQ8(m.inp,input),m.inpBias);
  const z=new Float32Array(n*4*d);for(let t=0;t<n;t++)for(let j=0;j<4*d;j++)z[t*4*d+j]=x[t*d+j%d]*m.upW[j];
  x=overlapCPU(z,m.upBias,2);checkpoints.upsample=x;
  for(const [i,B] of m.layers.entries()){
    let a=causalAttention(projectQ8(B.qkv,rmsNorm(x,B.n1)),d,heads,{window:m.window});
    x=add(x,channel(projectQ8(B.o,a),B.ls1,(v,w)=>v*w));
    const h=rmsNorm(x,B.n2),g=projectQ8(B.g,h),u=projectQ8(B.u,h);
    const gu=g.map((v,j)=>v/(1+Math.exp(-v))*u[j]);
    x=add(x,channel(projectQ8(B.w2,gu),B.ls2,(v,w)=>v*w));checkpoints["tf"+i]=x;
  }
  x=rmsNorm(x,m.tfNorm);checkpoints.transformer=x;
  if(warm>tail)x=x.subarray(2*(warm-tail)*d);
  x=causalConvCPU(x,m.conv0);checkpoints.conv0=x;
  for(const [i,S] of m.stages.entries()){
    x=overlapCPU(projectF32(S.w,snakeCPU(x,S.act),S.cin,2*S.r*S.cout),S.b,S.r);
    for(const R of S.res){const v=snakeCPU(causalConvCPU(snakeCPU(x,R.a1),R.c1),R.a2);x=add(x,bias(projectF32(R.w2,v,R.c1.cout,S.cout),R.b2));}
    checkpoints["stage"+i]=x;
  }
  const pcm=causalConvCPU(snakeCPU(x,m.outAct),m.out).map(Math.tanh);checkpoints.pcm=pcm;
  return {checkpoints,pcm:pcm.slice(tail*m.spf)};
}
export function pcmStats(pcm,frames,m){if(pcm.length!==frames*m.spf||!pcm.every(Number.isFinite))throw Error("解码 PCM 数量或数值异常");let ss=0,peak=0;for(const v of pcm){ss+=v*v;peak=Math.max(peak,Math.abs(v));}const rms=Math.sqrt(ss/pcm.length);if(peak>1.000001||rms<1e-7)throw Error("解码 PCM 振幅异常");return {samples:pcm.length,sampleRate:m.sr,seconds:pcm.length/m.sr,rms,peak};}
export function compareDecoder(actual,expected){const names=Object.keys(expected.checkpoints);if(Object.keys(actual.checkpoints).length!==names.length)throw Error("解码检查点数量不匹配");return names.map(name=>{try{return {name,...compareBackbone(actual.checkpoints[name],expected.checkpoints[name],DECODER_TOLERANCE)};}catch(e){throw Error("解码检查点 "+name+"："+e.message);}});}
