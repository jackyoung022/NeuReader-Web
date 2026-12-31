// Controlled acoustic-latent generation and feedback. Independent flow graph
// stays on GPU within the graph; Z & generated latent read back at explicit
// stage boundaries for diagnostics/feedback; not streaming speech.
import {readModel,MODEL_REVISION} from "./model.js";
import {adapterContext} from "./webgpu-probe.js";
import {backboneShaders} from "./webgpu-backbone.js";
import {createIncrementalGPU} from "./webgpu-incremental.js";
import {BACKBONE_FILE} from "./backbone-reference.js";
import {loadIncrementalModel,controlledStream,referenceStream,compareChunk,PREFILL_TOKENS} from "./incremental-reference.js";
import {loadFlowModel,flowCPU,fixedNoise,compareFlow,FLOW_TOLERANCE} from "./flow-reference.js";
const storage=(i,name,write=false)=>`@group(0) @binding(${i}) var<storage,${write?"read_write":"read"}> ${name}:array<f32>;\n`;
const flat=body=>`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3<u32>){let i=gid.x;${body}}`;
export function flowShaders(W,S){
  return {
    add:storage(0,"a")+storage(1,"b")+storage(2,"y",true)+flat("if(i<arrayLength(&y)){y[i]=a[i]+b[i];}"),
    silu:storage(0,"x")+storage(1,"y",true)+flat("if(i<arrayLength(&y)){let v=x[i];y[i]=v/(1.0+exp(clamp(-v,-80.0,80.0)));}"),
    mod:storage(0,"x")+storage(1,"a")+storage(2,"y",true)+flat(`if(i<${W}u){y[i]=x[i]*(1.0+a[${W}u+i])+a[i];}`),
    gated:storage(0,"h")+storage(1,"t")+storage(2,"a")+storage(3,"y",true)+flat(`if(i<${W}u){y[i]=h[i]+a[${W*2}u+i]*t[i];}`),
    euler:storage(0,"x")+storage(1,"v")+storage(2,"y",true)+flat(`if(i<arrayLength(&y)){y[i]=x[i]+v[i]/f32(${S});}`)
  };
}
export async function createFlowGPU(device,model,signal){
  const {W,S,Z,X,blocks}=model,shader=backboneShaders(W,8,1),flow=flowShaders(W,S),buffers=[],weights=new Map(),pipelines=new Map(),steps=[],velocities=[],frames=[];
  // Flow's normalization epsilon is 1e-6, unlike the backbone's 1e-5.
  const normCode=shader.norm.replace("0.00001","0.000001");
  let weightBytes=0,scratchBytes=0,closed=false,busy=false,poisoned=false,gpuError=null;
  const onError=e=>{gpuError=e.error||Error("WebGPU flow 执行错误");};device.addEventListener("uncapturederror",onError);
  const check=()=>{signal?.throwIfAborted();if(closed||poisoned)throw Error("Flow 会话不可用");if(gpuError)throw gpuError;};
  function buffer(dataOrBytes,usage){const size=typeof dataOrBytes==="number"?dataOrBytes:dataOrBytes.byteLength;if(size>device.limits.maxBufferSize||((usage&GPUBufferUsage.STORAGE)&&size>device.limits.maxStorageBufferBindingSize))throw Error("GPU buffer 超出设备限制");const b=device.createBuffer({size,usage});buffers.push(b);if(typeof dataOrBytes!=="number")device.queue.writeBuffer(b,0,dataOrBytes);return b;}
  const scratch=(n,usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC)=>{scratchBytes+=n*4;return buffer(n*4,usage);};
  function weight(data){if(!weights.has(data)){weights.set(data,buffer(data,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST));weightBytes+=data.byteLength;}return weights.get(data);}
  async function run(code,inputs,groups){check();let p=pipelines.get(code);if(!p){p=await device.createComputePipelineAsync({layout:"auto",compute:{module:device.createShaderModule({code}),entryPoint:"main"}});pipelines.set(code,p);}
    const group=device.createBindGroup({layout:p.getBindGroupLayout(0),entries:inputs.map((b,binding)=>({binding,resource:{buffer:b}}))});steps.push({p,group,groups});}
  async function element(code,inputs,n){const y=scratch(n);await run(code,[...inputs,y],[Math.ceil(n/64)]);return y;}
  async function affine(m,x){const y=scratch(m.rows);if(m.q8)await run(shader.q8(m.cols,m.rows),[weight(m.q8.packed),weight(m.q8.scales),x,y],[m.rows,1]);else await run(shader.f32(m.cols,m.rows),[weight(m.w),x,y],[m.rows,1]);return element(flow.add,[y,weight(m.b)],m.rows);}
  const ones=new Float32Array(W).fill(1),zeros=new Float32Array(W);
  async function norm(x,w=ones,b=zeros){const y=scratch(W);await run(normCode,[x,weight(w),weight(b),y],[1]);return y;}
  const start=performance.now();
  try{
    const z=scratch(Z,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),noise=scratch(X,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),cz=await affine(model.cond,z);
    let x=noise;
    for(let i=0;i<S;i++){
      const sy=await element(flow.silu,[await element(flow.add,[weight(model.time[i]),cz],W)],W),f=await affine(model.fada,sy);
      let h=await affine(model.inp,x);
      for(const B of blocks){
        const a=await affine(B.ada,sy),t=await element(flow.mod,[await norm(h,B.lnw,B.lnb),a],W);
        const mlp=await affine(B.mlp2,await element(flow.silu,[await affine(B.mlp0,t)],W));
        h=await element(flow.gated,[h,mlp,a],W);
      }
      const v=await affine(model.out,await element(flow.mod,[await norm(h),f],W));
      x=await element(flow.euler,[x,v],X);velocities.push(v);frames.push(x);
    }
    await device.queue.onSubmittedWorkDone();check();
    const setupMs=performance.now()-start,readback=buffer(2*S*X*4,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
    async function generate(zValue,noiseValue,{diagnostic=true}={}){
      check();if(busy)throw Error("Flow head 正在运行");if(zValue.length!==Z||noiseValue.length!==X||!zValue.every(Number.isFinite)||!noiseValue.every(Number.isFinite))throw Error("Flow head 输入无效");busy=true;
      try{
        device.queue.writeBuffer(z,0,zValue);device.queue.writeBuffer(noise,0,noiseValue);
        const encoder=device.createCommandEncoder();
        for(const {p,group,groups} of steps){const pass=encoder.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,group);pass.dispatchWorkgroups(...groups);pass.end();}
        if(diagnostic)for(const [i,b] of [...velocities,...frames].entries())encoder.copyBufferToBuffer(b,0,readback,i*X*4,X*4);
        device.queue.submit([encoder.finish()]);
        if(!diagnostic){await device.queue.onSubmittedWorkDone();check();return null;}
        await readback.mapAsync(GPUMapMode.READ);try{const all=new Float32Array(readback.getMappedRange()).slice(),chunks=Array.from({length:2*S},(_,i)=>all.subarray(i*X,(i+1)*X));
          check();return {velocities:chunks.slice(0,S),frames:chunks.slice(S),latent:chunks.at(-1)};
        }finally{readback.unmap();}
      }catch(error){poisoned=true;throw error;}finally{busy=false;}
    }
    return {generate,setupMs,weightBytes,weightUploadCount:weights.size,scratchBytes,dispatches:steps.length,destroy(){if(closed)return;closed=true;device.removeEventListener("uncapturederror",onError);for(const b of buffers)b.destroy();}};
  }catch(error){closed=true;device.removeEventListener("uncapturederror",onError);for(const b of buffers)b.destroy();throw error;}
}
export async function probeFlowFeedback(onStatus=()=>{},signal){
  signal?.throwIfAborted();onStatus("解析真实 NeuTTS 主干与 Flow Head 权重…");const bytes=await readModel(BACKBONE_FILE),backbone=loadIncrementalModel(bytes),flow=loadFlowModel(bytes),elements=controlledStream(backbone).slice(0,PREFILL_TOKENS);
  const {device,adapter}=await adapterContext(),cancel=()=>device.destroy();signal?.addEventListener("abort",cancel,{once:true});let kv,head;
  try{
    signal?.throwIfAborted();onStatus("建立 GPU 增量主干与四步 Flow Head…");kv=await createIncrementalGPU(device,backbone,{signal});head=await createFlowGPU(device,flow,signal);
    let result=await kv.append(elements),ref=referenceStream(backbone,elements),prefill=compareChunk(backbone,result,ref,0,PREFILL_TOKENS),feedback=[];
    const inputs=[];
    for(let i=0;i<3;i++){
      signal?.throwIfAborted();onStatus("验证模型实际生成并反馈 96 维声学帧 "+(i+1)+"/3…");
      // Actual GPU Z from prior append; fixed seed for reproducible numerical test.
      const z=result.z.slice(-flow.Z),noise=fixedNoise(flow.X,2026+i);
      let t=performance.now();const generated=await head.generate(z,noise),flowMs=performance.now()-t;
      const reference=flowCPU(flow,z,noise),checked=compareFlow(generated,reference);
      inputs.push({z,noise});
      const element={kind:"frame",values:generated.latent.slice()},position=elements.length;
      // Current experimental boundary: Z and latent are read to JS for
      // diagnostics; the actual GPU-generated latent is appended, not CPU's.
      elements.push(element);t=performance.now();result=await kv.append([element]);const appendMs=performance.now()-t;
      ref=referenceStream(backbone,elements);const appended=compareChunk(backbone,result,ref,position,1);
      feedback.push({position,flowMs,appendMs,flow:checked,appended});
    }
    onStatus("测量无诊断读回的声学 head 独立耗时…");const flowTrials=[];
    for(let r=0;r<3;r++)for(const {z,noise} of inputs){signal?.throwIfAborted();const t=performance.now();await head.generate(z,noise,{diagnostic:false});flowTrials.push(performance.now()-t);}
    const medianFlowMs=[...flowTrials].sort((a,b)=>a-b)[4];
    signal?.throwIfAborted();return {status:"pass",kind:"neutts-flow-controlled-latent-feedback",modelInference:false,modelRevision:MODEL_REVISION,adapter,flowSteps:flow.S,headDepth:flow.depth,latentWidth:flow.X,conditionalWidth:flow.Z,prefillTokens:PREFILL_TOKENS,generatedFrames:feedback.length,feedbackKind:"gpu-latent-readback-to-js-then-append",sampling:"deterministic-fixed-noise-no-event-grammar-or-guidance",intermediateReadbacksDuringFlow:0,stageBoundaryReadbacks:true,tolerance:FLOW_TOLERANCE,prefill,feedback,medianFlowMs,flowTrials,flowSetupMs:head.setupMs,flowWeightBytes:head.weightBytes,flowDispatches:head.dispatches,kvSetupMs:kv.setupMs,kvBytes:kv.kvBytes,testedAt:new Date().toISOString()};
  }finally{head?.destroy();kv?.destroy();signal?.removeEventListener("abort",cancel);device.destroy();}
}
