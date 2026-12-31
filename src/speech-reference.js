// Independent CPU incremental math reference with F16 K/V. Same model
// weights, different implementation from WGSL. For validation only.
import {inputEmbeddings,eventLogits} from "./incremental-reference.js";
import {layerNorm,projectQ8,projectF32,gelu} from "./backbone-reference.js";
import {roundHalf} from "./half.js";
const add=(a,b)=>a.map((v,i)=>v+b[i]);
export function createSpeechCPU(model,capacity=1024){
  const {d,heads,schedule,blocks,gates,zdim,events}=model,dh=d/heads,half=dh/2;
  const banks=schedule.map(()=>({k:new Float32Array(capacity*d),v:new Float32Array(capacity*d)}));
  let position=0;
  function one(el){
    if(position>=capacity)throw Error("CPU KV 容量超限");
    const pos=position,base=pos*d;let x=inputEmbeddings(model,[el]),x0;
    for(let i=0;i<schedule.length;i++){
      const {block,pass}=schedule[i],B=blocks[block],bank=banks[i];
      if(pass>=0&&(i===0||schedule[i-1].pass!==pass))x0=x;
      const qkv=projectQ8(B.qkv,layerNorm(x,B.ln1w,B.ln1b,d)),q=new Float32Array(d),att=new Float32Array(d);
      for(let h=0;h<heads;h++)for(let j=0;j<half;j++){
        const k=h*dh+j,a=pos/10000**(2*j/dh),co=Math.cos(a),si=Math.sin(a),u=qkv[k],v=qkv[k+half],ku=qkv[d+k],kv=qkv[d+k+half];
        q[k]=u*co-v*si;q[k+half]=u*si+v*co;
        bank.k[base+k]=roundHalf(Math.fround(ku*co-kv*si));bank.k[base+k+half]=roundHalf(Math.fround(ku*si+kv*co));
        bank.v[base+k]=roundHalf(qkv[2*d+k]);bank.v[base+k+half]=roundHalf(qkv[2*d+k+half]);
      }
      for(let h=0;h<heads;h++){
        const b=h*dh,scores=new Float64Array(pos+1);let max=-Infinity,sum=0;
        for(let t=0;t<=pos;t++){let dot=0;for(let j=0;j<dh;j++)dot+=q[b+j]*bank.k[t*d+b+j];scores[t]=dot/Math.sqrt(dh);max=Math.max(max,scores[t]);}
        for(let t=0;t<=pos;t++){scores[t]=Math.exp(scores[t]-max);sum+=scores[t];}
        for(let j=0;j<dh;j++){let dot=0;for(let t=0;t<=pos;t++)dot+=scores[t]/sum*bank.v[t*d+b+j];att[b+j]=dot;}
      }
      x=add(x,projectQ8(B.o,att));
      x=add(x,projectQ8(B.w2,projectQ8(B.w1,layerNorm(x,B.ln2w,B.ln2b,d)).map(gelu)));
      if(pass>=0&&(i===schedule.length-1||schedule[i+1].pass!==pass))x=x.map((a,j)=>x0[j]+(a-x0[j])*gates[pass]);
    }
    position++;const z=projectF32(model.zproj,layerNorm(x,model.lnw,model.lnb,d),d,zdim);
    return {z,logits:eventLogits(model,z)};
  }
  return {get position(){return position;},append(elements,{diagnostic=true}={}){const z=new Float32Array(elements.length*zdim),logits=new Float32Array(elements.length*events);elements.forEach((e,i)=>{const r=one(e);z.set(r.z,i*zdim);logits.set(r.logits,i*events);});return diagnostic?{z,logits}:{};}};
}
