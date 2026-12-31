// Reusable prefill/step graphs with one F16 K/V bank per scheduled layer.
// Weights and cache stay on GPU across appends; no per-layer CPU transfers.
// Event logits and frame/BOS inputs follow the pinned model; controlled frames
// are teacher-forced rather than model-generated, no waveform is produced.
import {readModel,MODEL_REVISION} from "./model.js";
import {adapterContext} from "./webgpu-probe.js";
import {backboneShaders} from "./webgpu-backbone.js";
import {BACKBONE_FILE} from "./backbone-reference.js";
import {KV_CAPACITY,KV_TOLERANCE,PREFILL_TOKENS,loadIncrementalModel,controlledStream,encodeElements,referenceStream,compareChunk} from "./incremental-reference.js";
const storage=(i,name,write=false,type="f32")=>`@group(0) @binding(${i}) var<storage,${write?"read_write":"read"}> ${name}:array<${type}>;\n`;
const flat=body=>`@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3<u32>){let i=gid.x;${body}}`;
const median=items=>{const sorted=[...items].sort((a,b)=>a-b);return sorted.length%2?sorted[sorted.length>>1]:(sorted[sorted.length/2-1]+sorted[sorted.length/2])/2;};
export function incrementalShaders(d,heads,xdim,events,n,capacity){
  const dh=d/heads,half=dh/2;
  return {
    input:storage(0,"ids",false,"u32")+storage(1,"kinds",false,"u32")+storage(2,"frames")+storage(3,"emb")+storage(4,"bos")+storage(5,"inp")+storage(6,"y",true)+flat(`
      if(i>=${n*d}u){return;}let t=i/${d}u;let j=i%${d}u;var a=emb[ids[t]*${d}u+j];
      if(kinds[t]==1u){a+=bos[j];}else if(kinds[t]==2u){var s=0.0;for(var k=0u;k<${xdim}u;k++){s+=inp[j*${xdim}u+k]*frames[t*${xdim}u+k];}a+=s;}y[i]=a;`),
    // Pack pairs separated by half a head. Keep Q as F32; K,V are rounded
    // to F16 by pack2x16float, no optional shader-f16 capability required.
    storeKV:storage(0,"qkv")+storage(1,"base",false,"u32")+storage(2,"q",true)+storage(3,"kc",true,"u32")+storage(4,"vc",true,"u32")+flat(`
      if(i>=${n*d/2}u){return;}
      let t=i/${d/2}u;let pos=base[0]+t;if(pos>=${capacity}u){return;}
      let h=(i%${d/2}u)/${half}u;let j=i%${half}u;
      let col=h*${dh}u+j;let src=t*${3*d}u+col;let dst=t*${d}u+col;
      let slot=pos*${d/2}u+h*${half}u+j;
      let ang=f32(pos)/pow(10000.0,2.0*f32(j)/f32(${dh}));let c=cos(ang);let s=sin(ang);
      let qa=qkv[src];let qb=qkv[src+${half}u];
      q[dst]=qa*c-qb*s;q[dst+${half}u]=qa*s+qb*c;
      let ka=qkv[src+${d}u];let kb=qkv[src+${d+half}u];
      kc[slot]=pack2x16float(vec2<f32>(ka*c-kb*s,ka*s+kb*c));
      vc[slot]=pack2x16float(vec2<f32>(qkv[src+${2*d}u],qkv[src+${2*d+half}u]));`),
    attention:storage(0,"q")+storage(1,"kc",false,"u32")+storage(2,"vc",false,"u32")+storage(3,"base",false,"u32")+storage(4,"y",true)+`
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) g:vec3<u32>){
  let t=g.x;let h=g.y;let last=base[0]+t;if(last>=${capacity}u){return;}
  let dst=t*${d}u+h*${dh}u;let head=h*${half}u;
  var scores:array<f32,${capacity}>;var m=-3.402823e38;
  for(var k=0u;k<=last;k++){var s=0.0;for(var j=0u;j<${half}u;j++){
    let v=unpack2x16float(kc[k*${d/2}u+head+j]);s+=q[dst+j]*v.x+q[dst+j+${half}u]*v.y;
  }scores[k]=s*inverseSqrt(f32(${dh}));m=max(m,scores[k]);}
  var sum=0.0;for(var k=0u;k<=last;k++){scores[k]=exp(scores[k]-m);sum+=scores[k];}
  for(var j=0u;j<${half}u;j++){var s=vec2<f32>(0.0);for(var k=0u;k<=last;k++){
    s+=(scores[k]/sum)*unpack2x16float(vc[k*${d/2}u+head+j]);
  }y[dst+j]=s.x;y[dst+j+${half}u]=s.y;}
}`,
    eventBias:storage(0,"x")+storage(1,"b")+storage(2,"y",true)+flat(`if(i<${n*events}u){y[i]=x[i]+b[i%${events}u];}`)
  };
}
export async function createIncrementalGPU(device,model,{capacity=KV_CAPACITY,batchSizes=[PREFILL_TOKENS,1],signal}={}){
  const {d,heads,ffn,zdim,xdim,events,schedule,blocks}=model;
  if(!Number.isInteger(capacity)||capacity<PREFILL_TOKENS||capacity>2048)throw Error("非法 KV 容量");
  if(!Array.isArray(batchSizes)||!batchSizes.includes(1)||new Set(batchSizes).size!==batchSizes.length||batchSizes.some(n=>!Number.isInteger(n)||n<1||n>32||n>capacity))throw Error("非法 prefill 批量");
  const buffers=[],weights=new Map(),pipelines=new Map(),graphs=new Map();
  let weightBytes=0,kvBytes=0,scratchBytes=0,position=0,busy=false,closed=false,poisoned=false,submissions=0;
  let gpuError=null;
  const onError=e=>{gpuError=e.error||Error("WebGPU 执行错误");};
  device.addEventListener("uncapturederror",onError);
  const check=()=>{signal?.throwIfAborted();if(closed||poisoned)throw Error("KV 会话不可用，请重新初始化");if(gpuError)throw gpuError;};
  function buffer(dataOrBytes,usage){const size=typeof dataOrBytes==="number"?dataOrBytes:dataOrBytes.byteLength;
    if(!(size>0)||size>device.limits.maxBufferSize||((usage&GPUBufferUsage.STORAGE)&&size>device.limits.maxStorageBufferBindingSize))throw Error("GPU buffer 超出设备限制");
    const b=device.createBuffer({size,usage});buffers.push(b);if(typeof dataOrBytes!=="number")device.queue.writeBuffer(b,0,dataOrBytes);return b;
  }
  const scratch=(count,usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC)=>{scratchBytes+=count*4;return buffer(count*4,usage);};
  function weight(data){if(!weights.has(data)){weights.set(data,buffer(data,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST));weightBytes+=data.byteLength;}return weights.get(data);}
  async function step(steps,code,inputs,groups){
    check();let p=pipelines.get(code);if(!p){p=await device.createComputePipelineAsync({layout:"auto",compute:{module:device.createShaderModule({code}),entryPoint:"main"}});pipelines.set(code,p);}
    const group=device.createBindGroup({layout:p.getBindGroupLayout(0),entries:inputs.map((b,binding)=>({binding,resource:{buffer:b}}))});steps.push({p,group,groups});
  }
  const start=performance.now();
  try{
    // Each scheduled application gets its own K/V; repeated physical blocks
    // reuse weights but must not alias cache entries from their earlier pass.
    const banks=schedule.map(()=>{const bytes=capacity*d*2;kvBytes+=bytes*2;return {k:buffer(bytes,GPUBufferUsage.STORAGE),v:buffer(bytes,GPUBufferUsage.STORAGE)};});
    for(const n of batchSizes){
      const shader=backboneShaders(d,heads,n),inc=incrementalShaders(d,heads,xdim,events,n,capacity),steps=[],layers=[];
      const ids=scratch(n,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),kinds=scratch(n,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),frames=scratch(n*xdim,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),base=scratch(1,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
      const run=(code,inputs,groups)=>step(steps,code,inputs,groups);
      const input=scratch(n*d);await run(inc.input,[ids,kinds,frames,weight(model.embeddings),weight(model.bos),weight(model.inp),input],[Math.ceil(n*d/64)]);
      async function norm(x,w,b){const y=scratch(n*d);await run(shader.norm,[x,weight(w),weight(b),y],[n]);return y;}
      async function q8(x,m){const y=scratch(n*m.rows);await run(shader.q8(m.cols,m.rows),[weight(m.packed),weight(m.scales),x,y],[m.rows,n]);return y;}
      async function add(a,b){const y=scratch(n*d);await run(shader.add,[a,b,y],[Math.ceil(n*d/64)]);return y;}
      let x=input,x0=null;
      for(let i=0;i<schedule.length;i++){
        const {block,pass}=schedule[i],B=blocks[block],bank=banks[i];
        if(pass>=0&&(i===0||schedule[i-1].pass!==pass))x0=x;
        const qkv=await q8(await norm(x,B.ln1w,B.ln1b),B.qkv),q=scratch(n*d),a=scratch(n*d);
        await run(inc.storeKV,[qkv,base,q,bank.k,bank.v],[Math.ceil(n*d/2/64)]);
        await run(inc.attention,[q,bank.k,bank.v,base,a],[n,heads]);
        x=await add(x,await q8(a,B.o));
        const f=await q8(await norm(x,B.ln2w,B.ln2b),B.w1),g=scratch(n*ffn);
        await run(shader.gelu,[f,g],[Math.ceil(n*ffn/64)]);x=await add(x,await q8(g,B.w2));
        if(pass>=0&&(i===schedule.length-1||schedule[i+1].pass!==pass)){
          const y=scratch(n*d);await run(shader.gate+flat(`if(i<arrayLength(&y)){y[i]=x0[i]+(x[i]-x0[i])*gates[${pass}u];}`),[x,x0,weight(model.gates),y],[Math.ceil(n*d/64)]);x=y;
        }
        layers.push(x);
      }
      const last=await norm(x,model.lnw,model.lnb),z=scratch(n*zdim);await run(shader.f32(d,zdim),[weight(model.zproj),last,z],[zdim,n]);
      const ev=scratch(n*events),logits=scratch(n*events);await run(shader.f32(zdim,events),[weight(model.eventW),z,ev],[events,n]);await run(inc.eventBias,[ev,weight(model.eventB),logits],[Math.ceil(n*events/64)]);
      const copies=[{b:input,count:n*d},...layers.map(b=>({b,count:n*d})),{b:z,count:n*zdim},{b:logits,count:n*events}];
      const values=copies.reduce((s,e)=>s+e.count,0),readback=buffer(values*4,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
      const outputCopies=copies.slice(-2),outputBuffer=buffer((n*(zdim+events))*4,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
      graphs.set(n,{ids,kinds,frames,base,steps,copies,readback,values,outputCopies,outputBuffer});
    }
    await device.queue.onSubmittedWorkDone();check();
    const setupMs=performance.now()-start;
    async function append(elements,{diagnostic=true}={}){
      check();if(busy)throw Error("同一 KV 会话不能并发 append");const n=elements.length,graph=graphs.get(n);
      if(!graph||position+n>capacity)throw Error("主干输入批量或 KV 容量超限");
      const encoded=encodeElements(model,elements),at=position;busy=true;
      try{
        device.queue.writeBuffer(graph.ids,0,encoded.ids);device.queue.writeBuffer(graph.kinds,0,encoded.kinds);device.queue.writeBuffer(graph.frames,0,encoded.frames);device.queue.writeBuffer(graph.base,0,Uint32Array.of(at));
        const encoder=device.createCommandEncoder(),copies=diagnostic==="output"?graph.outputCopies:graph.copies,readback=diagnostic==="output"?graph.outputBuffer:graph.readback;
        for(const {p,group,groups} of graph.steps){const pass=encoder.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,group);pass.dispatchWorkgroups(...groups);pass.end();}
        if(diagnostic){let offset=0;for(const {b,count} of copies){encoder.copyBufferToBuffer(b,0,readback,offset,count*4);offset+=count*4;}}
        device.queue.submit([encoder.finish()]);submissions++;
        let result={position:at,tokens:n};
        if(diagnostic){await readback.mapAsync(GPUMapMode.READ);try{
          const all=new Float32Array(readback.getMappedRange()).slice(),chunks=[];let offset=0;for(const {count} of copies){chunks.push(all.subarray(offset,offset+count));offset+=count;}
          result={...result,...(diagnostic==="output"?{}:{x:chunks[0],layers:chunks.slice(1,1+schedule.length)}),z:chunks.at(-2),logits:chunks.at(-1)};
        }finally{readback.unmap();}}else await device.queue.onSubmittedWorkDone();
        check();position+=n;return result;
      }catch(error){poisoned=true;throw error;}finally{busy=false;}
    }
    function reset(){check();if(busy)throw Error("KV 会话正在执行");position=0;/* stale slots cannot be attended because absolute position resets */}
    function destroy(){if(closed)return;closed=true;device.removeEventListener("uncapturederror",onError);for(const b of buffers)b.destroy();}
    return {append,reset,destroy,get position(){return position;},get submissions(){return submissions;},
      setupMs,weightBytes,weightUploadCount:weights.size,kvBytes,scratchBytes,capacity,cacheBanks:banks.length,dispatches:{prefill:graphs.get(PREFILL_TOKENS)?.steps.length,step:graphs.get(1).steps.length}};
  }catch(error){closed=true;device.removeEventListener("uncapturederror",onError);for(const b of buffers)b.destroy();throw error;}
}
export async function probeIncremental(onStatus=()=>{},signal){
  signal?.throwIfAborted();onStatus("读取实际 Mini 1 主干、BOS、帧投影和事件头权重…");
  const model=loadIncrementalModel(await readModel(BACKBONE_FILE)),first=controlledStream(model),second=controlledStream(model,true);
  onStatus("计算独立 F16 KV 全前缀 CPU 数值参考…");let t=performance.now();const ref1=referenceStream(model,first),ref2=referenceStream(model,second),cpuReferenceMs=performance.now()-t;
  const {device,adapter}=await adapterContext(),cancel=()=>device.destroy();signal?.addEventListener("abort",cancel,{once:true});
  let graph;
  try{
    signal?.throwIfAborted();onStatus("建立 GPU 驻留 prefill 与单步计算图…");graph=await createIncrementalGPU(device,model,{signal});
    async function validateSequence(elements,ref,prefill){
      graph.reset();const chunks=[];
      if(prefill)chunks.push(compareChunk(model,await graph.append(elements.slice(0,PREFILL_TOKENS)),ref,0,PREFILL_TOKENS));
      for(let i=prefill?PREFILL_TOKENS:0;i<elements.length;i++){signal?.throwIfAborted();chunks.push(compareChunk(model,await graph.append([elements[i]]),ref,i,1));}
      if(graph.position!==elements.length)throw Error("KV 位置计数不符");return chunks;
    }
    onStatus("验证 4-token prefill 与后续 8 次增量计算…");const mixed=await validateSequence(first,ref1,true);
    onStatus("重置 KV 后验证不同输入，检查历史污染…");const reset=await validateSequence(second,ref2,true);
    onStatus("再次重置并验证全单步模式…");const sequential=await validateSequence(first,ref1,false);
    onStatus("测量权重驻留、无诊断读回的 prefill 和逐步前向…");const prefillTrials=[],stepTrials=[];
    for(let r=0;r<3;r++){
      graph.reset();t=performance.now();await graph.append(first.slice(0,PREFILL_TOKENS),{diagnostic:false});prefillTrials.push(performance.now()-t);
      for(let i=PREFILL_TOKENS;i<first.length;i++){signal?.throwIfAborted();t=performance.now();await graph.append([first[i]],{diagnostic:false});stepTrials.push(performance.now()-t);}
    }
    return {status:"pass",kind:"neutts-incremental-f16-kv",modelInference:false,modelRevision:MODEL_REVISION,adapter,physicalLayers:model.layers,scheduledLayers:model.schedule.length,cacheBanks:graph.cacheBanks,capacity:graph.capacity,cachePrecision:"packed-f16-kv-f32-q",prefillTokens:PREFILL_TOKENS,streamTokens:first.length,eventClasses:model.events,latentWidth:model.xdim,inputKind:"controlled-token-bos-event-and-teacher-forced-frame",tolerance:KV_TOLERANCE,validation:{mixed,reset,sequential},cpuReferenceMs,setupMs:graph.setupMs,weightBytes:graph.weightBytes,weightUploadCount:graph.weightUploadCount,kvBytes:graph.kvBytes,scratchBytes:graph.scratchBytes,dispatches:graph.dispatches,submissions:graph.submissions,intermediateReadbacksDuringGraph:0,medianPrefillMs:median(prefillTrials),medianStepMs:median(stepTrials),prefillTrials,stepTrials,testedAt:new Date().toISOString()};
  }finally{graph?.destroy();signal?.removeEventListener("abort",cancel);device.destroy();}
}
