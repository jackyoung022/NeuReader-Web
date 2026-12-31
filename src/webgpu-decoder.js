// Cold or reference-warmed batch decoder graph: real Flow latents -> affH frame reconstruction ->
// MiniDec transformer -> causal SEANet -> normalized 24 kHz PCM. No linguistic
// inference in isolation, persistent streaming state, or native-runtime parity claimed here.
import {readModel,MODEL_REVISION} from "./model.js";
import {adapterContext} from "./webgpu-probe.js";
import {backboneShaders} from "./webgpu-backbone.js";
import {BACKBONE_FILE} from "./backbone-reference.js";
import {loadIncrementalModel,controlledStream,PREFILL_TOKENS} from "./incremental-reference.js";
import {createIncrementalGPU} from "./webgpu-incremental.js";
import {loadFlowModel,fixedNoise} from "./flow-reference.js";
import {createFlowGPU} from "./webgpu-flow.js";
import {DECODER_FILE,DECODER_FRAMES,DECODER_TOLERANCE,loadDecoder,decoderLayout,decoderCPU,compareDecoder,pcmStats} from "./decoder-reference.js";
const storage=(i,name,write=false)=>`@group(0) @binding(${i}) var<storage,${write?"read_write":"read"}> ${name}:array<f32>;\n`;
const flat=body=>`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) ng:vec3<u32>){let i=gid.x+gid.y*ng.x*64u;if(i>=arrayLength(&y)){return;}${body}}`;
const op=(names,body)=>names.map((n,i)=>storage(i,n)).join("")+storage(names.length,"y",true)+flat(body);
export function decoderShaders(d){
  return {
    concat:op(["a","b"],"if(i<arrayLength(&a)){y[i]=a[i];}else{y[i]=b[i-arrayLength(&a)];}"),
    slice:offset=>op(["x"],`y[i]=x[i+${offset}u];`),
    scale:factor=>op(["x"],`y[i]=x[i]*${factor.toExponential(9)};`),
    bias:c=>op(["x","b"],`y[i]=x[i]+b[i%${c}u];`),
    center:c=>op(["x","b"],`y[i]=x[i]-b[i%${c}u];`),
    affH:c=>op(["x","a","b"],`let v=x[i];let j=i%${c}u;y[i]=a[j]*v+b[j]-v;`),
    normalize:c=>op(["x","mu","sd"],`let j=i%${c}u;y[i]=(x[i]-mu[j])/sd[j];`),
    residual:c=>op(["x","a","w"],`y[i]=x[i]+a[i]*w[i%${c}u];`),
    addBias:c=>op(["x","a","b"],`y[i]=x[i]+a[i]+b[i%${c}u];`),
    swiglu:op(["g","u"],"let v=g[i];y[i]=v/(1.0+exp(clamp(-v,-80.0,80.0)))*u[i];"),
    snake:c=>op(["x","alpha","inv"],`let j=i%${c}u;let a=sin(alpha[j]*x[i]);y[i]=x[i]+inv[j]*a*a;`),
    tanh:op(["x"],"y[i]=clamp(tanh(x[i]),-1.0,1.0);"),
    depthwise:op(["x","w"],`let t=i/${4*d}u;let j=i%${4*d}u;y[i]=x[t*${d}u+j%${d}u]*w[j];`),
    overlap:(c,r)=>op(["z","b"],`let t=i/${c*r}u;let j=i%${c*r}u;var a=0.0;if(t>0u){a=z[(t-1u)*${2*c*r}u+${c*r}u+j];}y[i]=z[t*${2*c*r}u+j]+a+b[i%${c}u];`),
    rms:storage(0,"x")+storage(1,"w")+storage(2,"y",true)+`
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) g:vec3<u32>){
  let base=g.x*${d}u;var s=0.0;for(var j=0u;j<${d}u;j++){let v=x[base+j];s+=v*v;}
  let scale=inverseSqrt(s/f32(${d})+0.000001);for(var j=0u;j<${d}u;j++){y[base+j]=x[base+j]*scale*w[j];}
}`,
    conv:({cin,cout,k,dil})=>storage(0,"x")+storage(1,"w")+storage(2,"b")+storage(3,"y",true)+`
var<workgroup> partial:array<f32,64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32,@builtin(num_workgroups) ng:vec3<u32>){
  let t=g.y+g.z*ng.y;
  var s=0.0;for(var j=lane;j<${cin*k}u;j+=64u){
    let tap=j/${cin}u;let c=j%${cin}u;let delay=(${k-1}u-tap)*${dil}u;
    if(t>=delay){s+=w[(tap*${cout}u+g.x)*${cin}u+c]*x[(t-delay)*${cin}u+c];}
  }
  partial[lane]=s;workgroupBarrier();for(var z=32u;z>0u;z/=2u){if(lane<z){partial[lane]+=partial[lane+z];}workgroupBarrier();}
  if(lane==0u){y[t*${cout}u+g.x]=partial[0]+b[g.x];}
}`
  };
}
// Shared resources live only inside a GPU reader session. Graph activation
// buffers are still destroyed after each fragment, and no voice data is cached.
export function createDecoderResources(){
  const weights=new Map(),pipelines=new Map(),converted=new Map();let closed=false;
  return {weights,pipelines,converted,get closed(){return closed;},destroy(){if(closed)return;closed=true;for(const b of weights.values())b.destroy();weights.clear();pipelines.clear();converted.clear();}};
}
export async function createDecoderGPU(device,m,latents,signal,{warmY,resources,pcmOnly=false}={}){
  const {generated,warm,tail}=decoderLayout(m,latents,warmY),n=generated+warm,{X,d,heads,ff}=m,T=2*n,shader=backboneShaders(d,heads,T,m.window),dec=decoderShaders(d);
  const buffers=[],weights=resources?.weights??new Map(),pipelines=resources?.pipelines??new Map(),steps=[],checkpoints=[];
  if(resources?.closed)throw Error("GPU 解码资源已关闭");
  let weightBytes=0,activationBytes=0,closed=false,busy=false,poisoned=false,gpuError=null;
  const onError=e=>{gpuError=e.error||Error("WebGPU 解码器错误");};device.addEventListener("uncapturederror",onError);
  const check=()=>{signal?.throwIfAborted();if(closed||poisoned)throw Error("WebGPU 解码器不可用");if(gpuError)throw gpuError;};
  const destroy=()=>{if(closed)return;closed=true;device.removeEventListener("uncapturederror",onError);for(const b of buffers)b.destroy();};
  function buffer(dataOrBytes,usage,persistent=false){const size=typeof dataOrBytes==="number"?dataOrBytes:dataOrBytes.byteLength;if(!size||size>device.limits.maxBufferSize||((usage&GPUBufferUsage.STORAGE)&&size>device.limits.maxStorageBufferBindingSize))throw Error("解码 GPU buffer 超出限制");const b=device.createBuffer({size,usage});if(!persistent)buffers.push(b);if(typeof dataOrBytes!=="number")device.queue.writeBuffer(b,0,dataOrBytes);return b;}
  const scratch=count=>{activationBytes+=count*4;return buffer(count*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);};
  const weight=data=>{if(!weights.has(data)){weights.set(data,buffer(data,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,!!resources));weightBytes+=data.byteLength;}return weights.get(data);};
  function coefficient(data){if(!resources)return Float32Array.from(data);if(!resources.converted.has(data))resources.converted.set(data,Float32Array.from(data));return resources.converted.get(data);}
  async function step(code,inputs,groups){
    check();if(groups.some(g=>g>device.limits.maxComputeWorkgroupsPerDimension))throw Error("解码 dispatch 超出设备限制");
    let p=pipelines.get(code);if(!p){p=await device.createComputePipelineAsync({layout:"auto",compute:{module:device.createShaderModule({code}),entryPoint:"main"}});pipelines.set(code,p);if(resources&&pipelines.size>128)pipelines.delete(pipelines.keys().next().value);}
    const group=device.createBindGroup({layout:p.getBindGroupLayout(0),entries:inputs.map((b,binding)=>({binding,resource:{buffer:b}}))});steps.push({p,group,groups});
  }
  const limit=device.limits.maxComputeWorkgroupsPerDimension;
  const tiled=count=>{const x=Math.min(limit,Math.ceil(count/64));return [x,Math.ceil(count/(x*64))];};
  // Convolution/matmul time grows to >65535 positions. Use exact divisors
  // (no partial workgroups/barrier divergence).
  function timeGroups(rows,t){for(let z=Math.ceil(t/limit);z<=limit;z++){if(t%z===0)return [rows,t/z,z];}throw Error("解码时间维超限");}
  async function element(code,inputs,count){const y=scratch(count);await step(code,[...inputs,y],tiled(count));return y;}
  async function f32(w,x,cols,rows,t){const y=scratch(t*rows);const code=shader.f32(cols,rows).replace("@builtin(local_invocation_index) lane:u32){","@builtin(local_invocation_index) lane:u32,@builtin(num_workgroups) ng:vec3<u32>){let t=g.y+g.z*ng.y;").replaceAll("g.y*","t*");await step(code,[weight(w),x,y],timeGroups(rows,t));return y;}
  async function q8(w,x,t){const y=scratch(t*w.rows);await step(shader.q8(w.cols,w.rows),[weight(w.packed),weight(w.scales),x,y],[w.rows,t]);return y;}
  async function norm(x,w){const y=scratch(T*d);await step(dec.rms,[x,weight(w),y],[T]);return y;}
  const bias=(x,b,count)=>element(dec.bias(b.length),[x,weight(b)],count);
  const snake=(x,a,count)=>element(dec.snake(a.alpha.length),[x,weight(a.alpha),weight(a.inv)],count);
  const overlap=(x,b,r,t)=>element(dec.overlap(b.length,r),[x,weight(b)],t*r*b.length);
  const residual=(x,a,w)=>element(dec.residual(w.length),[x,a,weight(w)],T*d);
  async function conv(x,v,t){const y=scratch(t*v.cout);await step(dec.conv(v),[x,weight(v.w),weight(v.b),y],timeGroups(v.cout,t));return y;}
  const mark=(name,b)=>{checkpoints.push({name,b});return b;};
  const started=performance.now();
  try{
    const input=buffer(latents,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);activationBytes+=latents.byteLength;
    const scaled=await element(dec.scale(m.scale),[input],generated*X);
    let y=await bias(await f32(m.up,scaled,X,d,generated),m.mean,generated*d);
    const centered=await element(dec.center(d),[y,weight(m.mean)],generated*d),xp=await f32(m.down,centered,d,X,generated);
    const dx=await element(dec.affH(X),[xp,weight(coefficient(m.postA)),weight(coefficient(m.postB))],generated*X);
    y=mark("frames",await element(shader.add,[y,await f32(m.up,dx,X,d,generated)],generated*d));
    if(warm)y=await element(dec.concat,[buffer(warmY,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),y],n*d);
    const L=await f32(m.rvq,await f32(m.winv,y,d,d,n),d,d,n);
    const normed=mark("input",await element(dec.normalize(d),[L,weight(m.normMean),weight(m.std)],n*d));
    let x=await bias(await q8(m.inp,normed,n),m.inpBias,n*d);
    x=mark("upsample",await overlap(await element(dec.depthwise,[x,weight(m.upW)],n*4*d),m.upBias,2,n));
    for(const [i,B] of m.layers.entries()){
      const qkv=await q8(B.qkv,await norm(x,B.n1),T),qk=scratch(T*2*d),a=scratch(T*d);
      await step(shader.rope,[qkv,qk],[Math.ceil(T*d/64)]);await step(shader.attention,[qkv,qk,a],[T,heads]);
      x=await residual(x,await q8(B.o,a,T),B.ls1);
      const h=await norm(x,B.n2),g=await q8(B.g,h,T),u=await q8(B.u,h,T);
      const gu=await element(dec.swiglu,[g,u],T*ff);x=mark("tf"+i,await residual(x,await q8(B.w2,gu,T),B.ls2));
    }
    x=mark("transformer",await norm(x,m.tfNorm));
    let t=2*(tail+generated);if(warm>tail)x=await element(dec.slice(2*(warm-tail)*d),[x],t*d);
    x=mark("conv0",await conv(x,m.conv0,t));
    for(const [i,S] of m.stages.entries()){
      x=await overlap(await f32(S.w,await snake(x,S.act,t*S.cin),S.cin,2*S.r*S.cout,t),S.b,S.r,t);t*=S.r;
      for(const R of S.res){const mid=R.c1.cout,v=await snake(await conv(await snake(x,R.a1,t*S.cout),R.c1,t),R.a2,t*mid);x=await element(dec.addBias(S.cout),[x,await f32(R.w2,v,mid,S.cout,t),weight(R.b2)],t*S.cout);}
      x=mark("stage"+i,x);
    }
    const pcm=mark("pcm",await element(dec.tanh,[await conv(await snake(x,m.outAct,t*32),m.out,t)],t));if(t!==(tail+generated)*m.spf)throw Error("解码 GPU 样本数不匹配");
    await device.queue.onSubmittedWorkDone();check();
    const setupMs=performance.now()-started,readParts=pcmOnly?[checkpoints.at(-1)]:checkpoints,total=readParts.reduce((sum,{b})=>sum+b.size,0),readback=buffer(total,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
    async function run({diagnostic=true}={}){
      check();if(busy)throw Error("解码器正在运行");busy=true;
      try{
        const encoder=device.createCommandEncoder();
        for(const {p,group,groups} of steps){const pass=encoder.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,group);pass.dispatchWorkgroups(...groups);pass.end();}
        if(diagnostic){let offset=0;for(const {b} of readParts){encoder.copyBufferToBuffer(b,0,readback,offset,b.size);offset+=b.size;}}
        device.queue.submit([encoder.finish()]);
        if(!diagnostic){await device.queue.onSubmittedWorkDone();check();return null;}
        await readback.mapAsync(GPUMapMode.READ);
        try{const data=new Float32Array(readback.getMappedRange()).slice(),values={};let offset=0;for(const {name,b} of readParts){values[name]=data.subarray(offset,offset+b.size/4);offset+=b.size/4;}check();return {checkpoints:values,pcm:values.pcm.slice(tail*m.spf)};}finally{readback.unmap();}
      }catch(error){poisoned=true;throw error;}finally{busy=false;}
    }
    return {run,destroy,weightBytes,activationBytes,weightUploadCount:weights.size,setupMs,dispatches:steps.length,readbackBytes:total};
  }catch(error){destroy();throw error;}
}
export async function probeDecoder(onStatus=()=>{},signal){
  signal?.throwIfAborted();onStatus("读取并校验两份 NeuTTS 权重、解析 MiniDec 实际结构…");
  const bb=await readModel(BACKBONE_FILE),db=await readModel(DECODER_FILE),m=loadDecoder(bb,db),backbone=loadIncrementalModel(bb),flow=loadFlowModel(bb);
  const {device,adapter}=await adapterContext(),cancel=()=>device.destroy();signal?.addEventListener("abort",cancel,{once:true});let kv,head,graph;
  try{
    signal?.throwIfAborted();onStatus("使用真实 GPU 主干与 Flow Head 生成受控声学帧…");kv=await createIncrementalGPU(device,backbone,{signal});head=await createFlowGPU(device,flow,signal);
    let r=await kv.append(controlledStream(backbone).slice(0,PREFILL_TOKENS));const latents=new Float32Array(DECODER_FRAMES*m.X),generationTrials=[];
    for(let i=0;i<DECODER_FRAMES;i++){signal?.throwIfAborted();let t=performance.now();const g=await head.generate(r.z.slice(-flow.Z),fixedNoise(m.X,2026+i));latents.set(g.latent,i*m.X);r=await kv.append([{kind:"frame",values:g.latent.slice()}]);generationTrials.push(performance.now()-t);}
    head.destroy();head=null;kv.destroy();kv=null;
    onStatus("以相同 GPU 生成潜变量运行独立 CPU 解码参考…");let t=performance.now();const reference=decoderCPU(m,latents),cpuReferenceMs=performance.now()-t;
    onStatus("编译真实 WebGPU MiniDec / SEANet 解码图…");graph=await createDecoderGPU(device,m,latents,signal);
    onStatus("比较声学帧、Transformer、四级上采样和 PCM 的数值…");const actual=await graph.run(),validation=compareDecoder(actual,reference),stats=pcmStats(actual.pcm,DECODER_FRAMES,m);
    onStatus("测量不含诊断读回的 GPU 解码耗时…");const trials=[];
    for(let i=0;i<3;i++){signal?.throwIfAborted();t=performance.now();await graph.run({diagnostic:false});trials.push(performance.now()-t);}
    const medianMs=[...trials].sort((a,b)=>a-b)[1],report={status:"pass",kind:"neutts-controlled-webgpu-pcm",modelInference:false,linguisticSpeech:false,modelRevision:MODEL_REVISION,adapter,generatedFrames:DECODER_FRAMES,latentWidth:m.X,flowSteps:flow.S,source:"actual-gpu-flow-latents-with-controlled-prefix-and-noise",postCalibration:"affH",decoderLayers:m.layers.length,upsampleRatios:m.ratios,frameSamples:m.spf,...stats,reference:"independent-js-f32-weight-math-not-native-runtime-parity",tolerance:DECODER_TOLERANCE,validation,intermediateReadbacksDuringGraph:0,stageBoundaryReadbacks:true,generationTrials,cpuReferenceMs,setupMs:graph.setupMs,weightBytes:graph.weightBytes,activationBytes:graph.activationBytes,weightUploadCount:graph.weightUploadCount,dispatches:graph.dispatches,validationReadbackBytes:graph.readbackBytes,medianMs,decoderRTF:medianMs/(1000*stats.seconds),trials,testedAt:new Date().toISOString(),subjectiveListening:"not tested"};
    return {report,pcm:actual.pcm};
  }finally{graph?.destroy();head?.destroy();kv?.destroy();signal?.removeEventListener("abort",cancel);device.destroy();}
}
