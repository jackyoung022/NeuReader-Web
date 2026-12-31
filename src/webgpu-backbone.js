// Experimental full-prefix transformer with GPU-resident intermediate tensors.
// Same fixed Mini 1 weights; full-sequence F32 attention, not incremental F16 KV,
// voice-conditioned generation, waveform decoding, or production TTS.
import {readModel,MODEL_REVISION} from "./model.js";
import {adapterContext} from "./webgpu-probe.js";
import {BACKBONE_FILE,loadBackbone,backboneCPU,compareBackbone} from "./backbone-reference.js";
const median=items=>[...items].sort((a,b)=>a-b)[Math.floor(items.length/2)];
const storage=(i,name,write=false,type="f32")=>`@group(0) @binding(${i}) var<storage,${write?"read_write":"read"}> ${name}:array<${type}>;\n`;
const flat=body=>`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3<u32>){let i=gid.x;${body}}`;
export function backboneShaders(d,heads,n,window=n){
  const dh=d/heads,half=dh/2;
  return {
    norm:storage(0,"x")+storage(1,"w")+storage(2,"b")+storage(3,"y",true)+`
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) gid:vec3<u32>){
  let base=gid.x*${d}u;var m=0.0;var v=0.0;
  for(var j=0u;j<${d}u;j++){m+=x[base+j];}m/=f32(${d});
  for(var j=0u;j<${d}u;j++){let a=x[base+j]-m;v+=a*a;}
  let inv=inverseSqrt(v/f32(${d})+0.00001);
  for(var j=0u;j<${d}u;j++){y[base+j]=(x[base+j]-m)*inv*w[j]+b[j];}
}`,
    q8:(cols,rows)=>storage(0,"q",false,"u32")+storage(1,"scales")+storage(2,"x")+storage(3,"y",true)+`
var<workgroup> partial:array<f32,64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  var sum=0.0;for(var j=lane;j<${cols}u;j+=64u){let i=g.x*${cols}u+j;let raw=(q[i/4u]>>((i%4u)*8u))&255u;let w=select(i32(raw),i32(raw)-256,raw>=128u);sum+=f32(w)*scales[i/32u]*x[g.y*${cols}u+j];}
  partial[lane]=sum;workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u){if(lane<stride){partial[lane]+=partial[lane+stride];}workgroupBarrier();}
  if(lane==0u){y[g.y*${rows}u+g.x]=partial[0];}
}`,
    rope:storage(0,"qkv")+storage(1,"qk",true)+flat(`
  if(i>=${n*d}u){return;}let t=i/${d}u;let h=(i%${d}u)/${half}u;let j=i%${half}u;
  let src=t*${3*d}u+h*${dh}u+j;let dst=t*${2*d}u+h*${dh}u+j;
  let angle=f32(t)/pow(10000.0,f32(j)*2.0/f32(${dh}));let c=cos(angle);let s=sin(angle);
  let a=qkv[src];let b=qkv[src+${half}u];qk[dst]=a*c-b*s;qk[dst+${half}u]=a*s+b*c;`),
    attention:storage(0,"qkv")+storage(1,"qk")+storage(2,"y",true)+`
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) g:vec3<u32>){
  let t=g.x;let h=g.y;var scores:array<f32,${n}>;var m=-3.402823e38;let first=max(t+1u,${window}u)-${window}u;
  for(var k=first;k<=t;k++){
    var s=0.0;for(var j=0u;j<${dh}u;j++){s+=qk[t*${2*d}u+h*${dh}u+j]*qk[k*${2*d}u+${d}u+h*${dh}u+j];}
    scores[k]=s*inverseSqrt(f32(${dh}));m=max(m,scores[k]);
  }
  var sum=0.0;for(var k=first;k<=t;k++){scores[k]=exp(scores[k]-m);sum+=scores[k];}
  for(var j=0u;j<${dh}u;j++){var s=0.0;for(var k=first;k<=t;k++){s+=scores[k]/sum*qkv[k*${3*d}u+${2*d}u+h*${dh}u+j];}y[t*${d}u+h*${dh}u+j]=s;}
}`,
    add:storage(0,"a")+storage(1,"b")+storage(2,"y",true)+flat(`if(i<arrayLength(&y)){y[i]=a[i]+b[i];}`),
    gelu:storage(0,"x")+storage(1,"y",true)+flat(`if(i<arrayLength(&y)){let v=x[i];let a=0.7978845608*(v+0.044715*v*v*v);y[i]=v/(1.0+exp(clamp(-2.0*a,-80.0,80.0)));}`),
    gate:storage(0,"x")+storage(1,"x0")+storage(2,"gates")+storage(3,"y",true), // per-pass constant appended by builder
    f32:(cols,rows)=>storage(0,"w")+storage(1,"x")+storage(2,"y",true)+`
var<workgroup> partial:array<f32,64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  var s=0.0;for(var j=lane;j<${cols}u;j+=64u){s+=w[g.x*${cols}u+j]*x[g.y*${cols}u+j];}
  partial[lane]=s;workgroupBarrier();for(var z=32u;z>0u;z/=2u){if(lane<z){partial[lane]+=partial[lane+z];}workgroupBarrier();}
  if(lane==0u){y[g.y*${rows}u+g.x]=partial[0];}
}`
  };
}
async function prepareGraph(device,model,signal){
  const {d,heads,ffn,zdim,schedule,blocks}=model,n=model.input.length/d,shader=backboneShaders(d,heads,n);
  const buffers=[],weights=new Map(),pipelines=new Map(),steps=[],checkpoints=[];
  let weightBytes=0,activationBytes=0,uploadCount=0;
  function buffer(dataOrBytes,usage){const size=typeof dataOrBytes==="number"?dataOrBytes:dataOrBytes.byteLength;if(size>device.limits.maxBufferSize||((usage&GPUBufferUsage.STORAGE)&&size>device.limits.maxStorageBufferBindingSize))throw Error("GPU buffer 超出设备限制");const b=device.createBuffer({size,usage});buffers.push(b);if(typeof dataOrBytes!=="number")device.queue.writeBuffer(b,0,dataOrBytes);return b;}
  const scratch=count=>{activationBytes+=count*4;return buffer(count*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);};
  function weight(data){if(!weights.has(data)){weights.set(data,buffer(data,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST));weightBytes+=data.byteLength;uploadCount++;}return weights.get(data);}
  async function step(code,inputs,groups){signal?.throwIfAborted();let p=pipelines.get(code);if(!p){p=await device.createComputePipelineAsync({layout:"auto",compute:{module:device.createShaderModule({code}),entryPoint:"main"}});pipelines.set(code,p);}
    const group=device.createBindGroup({layout:p.getBindGroupLayout(0),entries:inputs.map((b,binding)=>({binding,resource:{buffer:b}}))});steps.push({p,group,groups});
  }
  async function norm(x,w,b){const y=scratch(n*d);await step(shader.norm,[x,weight(w),weight(b),y],[n]);return y;}
  async function q8(x,m){const y=scratch(n*m.rows);await step(shader.q8(m.cols,m.rows),[weight(m.packed),weight(m.scales),x,y],[m.rows,n]);return y;}
  async function add(a,b){const y=scratch(n*d);await step(shader.add,[a,b,y],[Math.ceil(n*d/64)]);return y;}
  const started=performance.now();
  try{
    const input=buffer(model.input,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);activationBytes+=model.input.byteLength;
    let x=input,x0=null;
    for(let i=0;i<schedule.length;i++){
      const {block,pass}=schedule[i],B=blocks[block];
      if(pass>=0&&(i===0||schedule[i-1].pass!==pass))x0=x;
      const qkv=await q8(await norm(x,B.ln1w,B.ln1b),B.qkv),qk=scratch(n*2*d),a=scratch(n*d);
      await step(shader.rope,[qkv,qk],[Math.ceil(n*d/64)]);
      await step(shader.attention,[qkv,qk,a],[n,heads]);
      x=await add(x,await q8(a,B.o));
      const f=await q8(await norm(x,B.ln2w,B.ln2b),B.w1),g=scratch(n*ffn);
      await step(shader.gelu,[f,g],[Math.ceil(n*ffn/64)]);
      x=await add(x,await q8(g,B.w2));
      if(pass>=0&&(i===schedule.length-1||schedule[i+1].pass!==pass)){
        const y=scratch(n*d);await step(shader.gate+flat(`if(i<arrayLength(&y)){y[i]=x0[i]+(x[i]-x0[i])*gates[${pass}u];}`),[x,x0,weight(model.gates),y],[Math.ceil(n*d/64)]);x=y;
      }
      checkpoints.push(x);
    }
    const last=await norm(x,model.lnw,model.lnb),z=scratch(n*zdim);await step(shader.f32(d,zdim),[weight(model.zproj),last,z],[zdim,n]);
    await device.queue.onSubmittedWorkDone();signal?.throwIfAborted();
    const setupMs=performance.now()-started,checkpointBytes=n*d*4,zBytes=n*zdim*4,totalBytes=checkpoints.length*checkpointBytes+zBytes,readback=buffer(totalBytes,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
    function submit(copy){const encoder=device.createCommandEncoder();for(const {p,group,groups} of steps){const pass=encoder.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,group);pass.dispatchWorkgroups(...groups);pass.end();}
      if(copy){checkpoints.forEach((b,i)=>encoder.copyBufferToBuffer(b,0,readback,i*checkpointBytes,checkpointBytes));encoder.copyBufferToBuffer(z,0,readback,checkpoints.length*checkpointBytes,zBytes);}
      device.queue.submit([encoder.finish()]);
    }
    async function read(){submit(true);await readback.mapAsync(GPUMapMode.READ);try{const all=new Float32Array(readback.getMappedRange()).slice();return {checkpoints:checkpoints.map((_,i)=>all.subarray(i*n*d,(i+1)*n*d)),z:all.subarray(checkpoints.length*n*d)};}finally{readback.unmap();}}
    return {submit,read,setupMs,weightBytes,activationBytes,uploadCount,dispatches:steps.length,readbackBytes:totalBytes,destroy(){for(const b of buffers)b.destroy();}};
  }catch(error){for(const b of buffers)b.destroy();throw error;}
}
export async function probeBackbone(onStatus=()=>{},signal){
  signal?.throwIfAborted();onStatus("读取固定 NeuTTS 主干权重…");
  const model=loadBackbone(await readModel(BACKBONE_FILE));signal?.throwIfAborted();
  // Use independent scalar JS reference and compare every scheduled block,
  // not merely the final projection. No raw weight/activation is exported.
  onStatus("计算 12 层 CPU 参考前向…");let t=performance.now();const reference=backboneCPU(model),cpuReferenceMs=performance.now()-t;
  const {device,adapter}=await adapterContext();const cancel=()=>device.destroy();signal?.addEventListener("abort",cancel,{once:true});
  let graph;
  try{
    signal?.throwIfAborted();onStatus("建立 GPU 驻留主干计算图…");graph=await prepareGraph(device,model,signal);
    onStatus("验证各层 GPU 激活与最终 Z 投影…");const checked=await graph.read();
    const checkpoints=checked.checkpoints.map((x,i)=>({...model.schedule[i],...compareBackbone(x,reference.checkpoints[i])}));
    const projection=compareBackbone(checked.z,reference.z),trials=[],readbackTrials=[];
    for(let i=0;i<5;i++){signal?.throwIfAborted();t=performance.now();graph.submit(false);await device.queue.onSubmittedWorkDone();trials.push(performance.now()-t);}
    for(let i=0;i<3;i++){signal?.throwIfAborted();t=performance.now();const result=await graph.read();readbackTrials.push(performance.now()-t);result.checkpoints.forEach((x,j)=>compareBackbone(x,reference.checkpoints[j]));compareBackbone(result.z,reference.z);}
    signal?.throwIfAborted();
    return {status:"pass",kind:"neutts-backbone-full-prefix",modelInference:false,modelRevision:MODEL_REVISION,adapter,physicalLayers:model.layers,scheduledLayers:model.schedule.length,tokens:model.tokenIds.length,inputKind:"controlled-token-embedding-rows",tokenIds:model.tokenIds,attentionPrecision:"f32-full-sequence-no-kv-cache",schedule:model.schedule,checkpoints,projection,cpuReferenceMs,setupMs:graph.setupMs,weightBytes:graph.weightBytes,activationBytes:graph.activationBytes,weightUploadCount:graph.uploadCount,dispatches:graph.dispatches,intermediateReadbacksDuringGraph:0,validationReadbackBytes:graph.readbackBytes,medianMs:median(trials),medianReadbackMs:median(readbackTrials),trials,readbackTrials,testedAt:new Date().toISOString()};
  }finally{graph?.destroy();signal?.removeEventListener("abort",cancel);device.destroy();}
}
