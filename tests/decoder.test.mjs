import test from "node:test";
import assert from "node:assert/strict";
import {inspectGGUF} from "../src/gguf-inspect.js";
import {causalConvCPU,overlapCPU,rmsNorm,snakeCPU,decoderFrames,pcmStats,compareDecoder} from "../src/decoder-reference.js";
import {decoderShaders} from "../src/webgpu-decoder.js";

test("selected GGUF decoder metadata supports bounded float scalars and typed arrays",()=>{
  const num=(n,type="u32")=>{const b=Buffer.alloc(type==="u64"||type==="f64"?8:4);if(type==="u64")b.writeBigUInt64LE(BigInt(n));else if(type==="f64")b.writeDoubleLE(n);else if(type==="f32")b.writeFloatLE(n);else if(type==="i32")b.writeInt32LE(n);else b.writeUInt32LE(n);return b;};
  const str=s=>Buffer.concat([num(Buffer.byteLength(s),"u64"),Buffer.from(s)]);
  const head=Buffer.concat([Buffer.from("GGUF"),num(3),num(0,"u64"),num(3,"u64"),
    str("scale"),num(6),num(1.25,"f32"),
    str("ratios"),num(9),num(5),num(3,"u64"),num(8,"i32"),num(6,"i32"),num(4,"i32"),
    str("post"),num(9),num(12),num(2,"u64"),num(.125,"f64"),num(-.25,"f64")]);
  const bytes=Buffer.concat([head,Buffer.alloc((32-head.length%32)%32)]);
  const {metadata}=inspectGGUF(bytes,{metadataKeys:["scale","ratios","post"]});
  assert.equal(metadata.scale,1.25);assert.deepEqual(metadata.ratios,[8,6,4]);assert.deepEqual(metadata.post,[.125,-.25]);
  assert.deepEqual(Object.keys(inspectGGUF(bytes).metadata),[]);
});
test("causal convolution uses old-to-new taps, zero history and dilation, no future data",()=>{
  const c={w:Float32Array.of(10,1),b:Float32Array.of(.5),cin:1,cout:1,k:2,dil:2},input=Float32Array.of(1,2,3,4);
  assert.deepEqual([...causalConvCPU(input,c)],[1.5,2.5,13.5,24.5]);
  assert.deepEqual([...causalConvCPU(input.slice(0,3),c)],[1.5,2.5,13.5]);
});
test("transposed-convolution overlap adds previous tail only and applies bias once",()=>{
  const z=Float32Array.of(1,2,3,4,10,20,30,40);
  assert.deepEqual([...overlapCPU(z,Float32Array.of(.5),2)],[1.5,2.5,13.5,24.5]);
  assert.deepEqual([...overlapCPU(z.slice(0,4),Float32Array.of(.5),2)],[1.5,2.5]);
});
test("decoder RMSNorm and Snake preserve shape and handle zero input",()=>{
  const a=Float32Array.of(1,0,-1,0);const y=rmsNorm(a,Float32Array.of(1,2));
  assert.ok(Math.abs(y[0]-Math.SQRT2)<1e-5);assert.equal(y[1],0);assert.equal(y[2],-y[0]);
  const s=snakeCPU(Float32Array.of(0,Math.PI/2),{alpha:Float32Array.of(1),inv:Float32Array.of(.5)});
  assert.equal(s[0],0);assert.ok(Math.abs(s[1]-(Math.PI/2+.5))<1e-6);
});
test("decoder refuses invalid latent window, silent, nonfinite, or divergent PCM",()=>{
  const m={X:2,window:6,spf:2,sr:24000};
  assert.equal(decoderFrames(m,Float32Array.of(1,2,3,4)),2);
  for(const a of [new Float32Array(0),new Float32Array(8),Float32Array.of(NaN,0),Float32Array.of(1)])assert.throws(()=>decoderFrames(m,a),/无效/);
  for(const a of [Float32Array.of(0,0),Float32Array.of(NaN,0),Float32Array.of(2,0),Float32Array.of(1)])assert.throws(()=>pcmStats(a,1,m),/异常/);
  const ref={checkpoints:{pcm:Float32Array.of(.25,-.25)}};
  assert.equal(compareDecoder(ref,ref)[0].relativeL2,0);
  assert.throws(()=>compareDecoder({checkpoints:{pcm:Float32Array.of(.25,.25)}},ref),/pcm/);
});
test("GPU decoder shaders have guarded output, causal indexing and affH",()=>{
  const s=decoderShaders(512);assert.match(s.affH(96),/a\[j\]\*v\+b\[j\]-v/);
  assert.match(s.overlap(256,8),/if\(t>0u\)/);
  assert.match(s.conv({cin:64,cout:32,k:3,dil:9}),/if\(t>=delay\)/);
  assert.match(s.rms,/0\.000001/);assert.match(s.tanh,/clamp\(tanh/);
});
