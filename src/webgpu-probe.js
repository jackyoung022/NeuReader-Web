// WebGPU operator validation. CPU reference is JS numerical ground truth, not
// the optimized NeuTTS WASM backend. Model probes read only authorized GGUF
// from IndexedDB; no model data or report is sent over the network.
import {MODEL_REVISION,readModel} from "./model.js";
import {inspectGGUF,extractQ8Matrix} from "./gguf-inspect.js";
export const PROBE_SHAPE=Object.freeze({rows:1024,cols:512,block:32});
export const MODEL_Q8_TARGETS=Object.freeze([
  {file:"neutts-backbone-q8_0.gguf",name:"blocks.0.qkv.weight"},
  {file:"neutts-backbone-q8_0.gguf",name:"blocks.0.w1.weight"},
  {file:"neutts-backbone-q8_0.gguf",name:"blocks.0.w2.weight"},
  {file:"neutts-decoder-q8_0.gguf",name:"tf.0.qkv"},
  {file:"neutts-decoder-q8_0.gguf",name:"tf.0.w2"}
]);
export function makeQ8Probe({rows,cols,block}=PROBE_SHAPE){
  if(!Number.isInteger(rows)||!Number.isInteger(cols)||rows<1||cols<1||block!==32||cols%block)throw Error("无效 Q8 算子维度");
  const packed=new Uint32Array(rows*cols/4),scales=new Float32Array(rows*cols/block),input=new Float32Array(cols);
  for(let i=0;i<packed.length;i++){let v=0;for(let j=0;j<4;j++)v|=((i*13+j*37+17)&255)<<(j*8);packed[i]=v>>>0;}
  for(let i=0;i<scales.length;i++)scales[i]=.003+(i%13)*.0001;
  for(let i=0;i<input.length;i++)input[i]=Math.sin(i*.11);
  return {rows,cols,block,packed,scales,input};
}
export function q8Reference({rows,cols,block,packed,scales,input}){
  const result=new Float32Array(rows);
  for(let row=0;row<rows;row++){let acc=0;for(let col=0;col<cols;col++){const i=row*cols+col,u=(packed[i>>2]>>>((i&3)*8))&255,q=u>=128?u-256:u;acc+=q*scales[Math.floor(i/block)]*input[col];}result[row]=acc;}
  return result;
}
export function compareQ8Output(values,ref){
  if(values.length!==ref.length||!ref.length)throw Error("Q8 输出维度不一致");
  let maxError=0,maxRef=0,errorPower=0,refPower=0;
  for(let i=0;i<ref.length;i++){const a=values[i],b=ref[i];if(!Number.isFinite(a)||!Number.isFinite(b))throw Error("Q8 输出包含非有限值");const d=a-b;maxError=Math.max(maxError,Math.abs(d));maxRef=Math.max(maxRef,Math.abs(b));errorPower+=d*d;refPower+=b*b;}
  const relativeL2=Math.sqrt(errorPower/Math.max(refPower,1e-20)),limit=1e-4+maxRef*1e-4;
  if(maxError>limit||relativeL2>1e-4)throw Error(`WebGPU Q8 数值一致性失败：最大误差 ${maxError}，相对 L2 ${relativeL2}`);
  return {maxError,maxRef,relativeL2,limit};
}
const median=a=>{const v=[...a].sort((x,y)=>x-y);return (v[Math.floor((v.length-1)/2)]+v[Math.floor(v.length/2)])/2;};
export async function adapterContext(){
  if(!navigator.gpu)throw Error("浏览器不支持 WebGPU 或运行环境不是安全上下文");
  const adapter=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});if(!adapter)throw Error("无法获取 WebGPU 适配器（可在普通 Chrome 页面重试）");
  const info=adapter.info,device=await adapter.requestDevice();
  return {device,adapter:{vendor:info?.vendor??"",architecture:info?.architecture??"",device:info?.device??"",description:info?.description??"",isFallbackAdapter:info?.isFallbackAdapter??adapter.isFallbackAdapter??null,features:[...adapter.features],maxStorageBufferBindingSize:device.limits.maxStorageBufferBindingSize}};
}
async function runMatrix(device,matrix){
  const {rows,cols,block,packed,scales,input}=matrix,outputBytes=rows*4,buffers=[];
  if(rows>device.limits.maxComputeWorkgroupsPerDimension||Math.max(packed.byteLength,scales.byteLength,input.byteLength,outputBytes)>device.limits.maxStorageBufferBindingSize)throw Error("设备缓冲区限制不足");
  const make=(data,usage)=>{const b=device.createBuffer({size:typeof data==="number"?data:data.byteLength,usage});buffers.push(b);if(typeof data!=="number")device.queue.writeBuffer(b,0,data);return b;};
  try{
    let started=performance.now();const ref=q8Reference(matrix);const cpuReferenceMs=performance.now()-started;
    started=performance.now();const weights=make(packed,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),scale=make(scales,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),x=make(input,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),y=make(outputBytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),readback=make(outputBytes,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
    await device.queue.onSubmittedWorkDone();const uploadMs=performance.now()-started;
    const shader=device.createShaderModule({code:`
@group(0) @binding(0) var<storage,read> q : array<u32>;
@group(0) @binding(1) var<storage,read> scales : array<f32>;
@group(0) @binding(2) var<storage,read> x : array<f32>;
@group(0) @binding(3) var<storage,read_write> y : array<f32>;
var<workgroup> partial : array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group : vec3<u32>, @builtin(local_invocation_index) lane : u32) {
  let row=group.x;
  var sum=0.0;
  for(var col=lane;col<${cols}u;col=col+64u){
    let i=row*${cols}u+col;
    let raw=(q[i/4u]>>((i%4u)*8u))&255u;
    let weight=select(i32(raw),i32(raw)-256,raw>=128u);
    sum += f32(weight)*scales[i/${block}u]*x[col];
  }
  partial[lane]=sum;
  workgroupBarrier();
  for(var stride=32u;stride>0u;stride=stride/2u){
    if(lane<stride){partial[lane]+=partial[lane+stride];}
    workgroupBarrier();
  }
  if(lane==0u){y[row]=partial[0];}
}`});
    const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module:shader,entryPoint:"main"}});
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[weights,scale,x,y].map((buffer,binding)=>({binding,resource:{buffer}}))});
    function dispatch(copy=false){const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(rows);pass.end();if(copy)encoder.copyBufferToBuffer(y,0,readback,0,outputBytes);device.queue.submit([encoder.finish()]);}
    async function read(){dispatch(true);await readback.mapAsync(GPUMapMode.READ);const values=new Float32Array(readback.getMappedRange()).slice();readback.unmap();return values;}
    const accuracy=compareQ8Output(await read(),ref);
    const dispatchTrials=[],readbackTrials=[];
    for(let i=0;i<8;i++){const start=performance.now();dispatch();await device.queue.onSubmittedWorkDone();dispatchTrials.push(performance.now()-start);}
    for(let i=0;i<5;i++){const start=performance.now();const result=await read();readbackTrials.push(performance.now()-start);compareQ8Output(result,ref);}
    return {rows,cols,block,...accuracy,cpuReferenceMs,uploadMs,medianMs:median(dispatchTrials),medianReadbackMs:median(readbackTrials),dispatchTrials,readbackTrials};
  }finally{for(const b of buffers)b.destroy();}
}
export async function probeWebGPU(){
  const {device,adapter}=await adapterContext();try{return {kind:"synthetic-q8-operator",modelInference:false,adapter,features:adapter.features,...await runMatrix(device,makeQ8Probe())};}finally{device.destroy();}
}
export async function probeNeuTTSWebGPU(onStatus=()=>{},signal){
  signal?.throwIfAborted();
  const {device,adapter}=await adapterContext(),results=[],inventory=[];
  const cancel=()=>device.destroy();signal?.addEventListener("abort",cancel,{once:true});
  try{
    signal?.throwIfAborted();
    for(const file of new Set(MODEL_Q8_TARGETS.map(t=>t.file))){
      signal?.throwIfAborted();
      onStatus("正在读取并校验本地 NeuTTS GGUF："+file);const bytes=await readModel(file),desc=inspectGGUF(bytes);
      inventory.push({file,tensorCount:desc.tensorCount,q8Matrices:desc.tensors.filter(t=>t.type===8&&t.dimensions.length===2).length});
      for(const target of MODEL_Q8_TARGETS.filter(t=>t.file===file)){
        signal?.throwIfAborted();
        const tensor=desc.tensors.find(t=>t.name===target.name);if(!tensor)throw Error("固定模型张量不存在："+target.name);
        onStatus("运行真实权重 WebGPU matvec："+target.name);
        results.push({file,tensor:target.name,ggmlType:"Q8_0",...await runMatrix(device,extractQ8Matrix(bytes,tensor))});
      }
    }
    signal?.throwIfAborted();return {status:"pass",kind:"neutts-real-q8-operators",modelInference:false,modelRevision:MODEL_REVISION,adapter,inventory,results,testedAt:new Date().toISOString()};
  }finally{signal?.removeEventListener("abort",cancel);device.destroy();}
}
