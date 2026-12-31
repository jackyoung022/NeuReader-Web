// Minimal bounded GGUF v3 descriptor reader for authorized Mini 1 files.
// Does not run a model, expose tensor values, or load metadata strings not used.
const widths={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8};
const Q8_0=8,decoder=new TextDecoder("utf-8",{fatal:true});
export function inspectGGUF(bytes,{metadataKeys=[]}={}){
  if(!(bytes instanceof Uint8Array)||bytes.length<24)throw Error("GGUF 文件不完整");
  const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);let p=0;
  function requireBytes(n){if(!Number.isSafeInteger(n)||n<0||n>bytes.length-p)throw Error("GGUF 数据越界");}
  function u32(){requireBytes(4);const n=v.getUint32(p,true);p+=4;return n;}
  function u64(){requireBytes(8);const n=v.getBigUint64(p,true);p+=8;if(n>BigInt(Number.MAX_SAFE_INTEGER))throw Error("GGUF 64 位索引超出安全范围");return Number(n);}
  function skip(n){requireBytes(n);p+=n;}
  function str(read=true){const n=u64();requireBytes(n);const s=read?decoder.decode(bytes.subarray(p,p+n)):undefined;p+=n;return s;}
  function skipValue(type,depth=0){
    if(Object.hasOwn(widths,type)){skip(widths[type]);return;}
    if(type===8){str(false);return;}
    if(type===9&&depth===0){const element=u32(),n=u64();if(n>1e7)throw Error("GGUF 元数据数组过大");if(Object.hasOwn(widths,element)){skip(n*widths[element]);return;}if(element!==8)throw Error("GGUF 数组类型不支持");for(let i=0;i<n;i++)str(false);return;}
    throw Error("未知 GGUF 元数据类型："+type);
  }
  function selectedValue(type,key){
    if(type===8)return str();
    const readers={4:"getUint32",5:"getInt32",6:"getFloat32",12:"getFloat64"};
    const scalar=t=>{if(!readers[t])throw Error("不支持的指定 GGUF 元数据类型："+key);const n=widths[t];requireBytes(n);const x=v[readers[t]](p,true);p+=n;if(!Number.isFinite(x))throw Error("非有限 GGUF 元数据："+key);return x;};
    if(type===9){const t=u32(),n=u64();if(n>4096)throw Error("指定 GGUF 数组过大："+key);return Array.from({length:n},()=>scalar(t));}
    return scalar(type);
  }
  if(decoder.decode(bytes.subarray(0,4))!=="GGUF")throw Error("GGUF 文件头错误");p=4;
  const version=u32();if(version!==3)throw Error("仅支持当前 Mini 1 的 GGUF v3");
  const tensorCount=u64(),metadataCount=u64();if(tensorCount>100000||metadataCount>100000)throw Error("GGUF 描述数量异常");
  let alignment=32;const metadata=Object.create(null),wanted=new Set(metadataKeys);
  for(let i=0;i<metadataCount;i++){const key=str(),type=u32();if(key==="general.alignment"){if(type!==4)throw Error("GGUF 对齐类型错误");alignment=u32();}else if(wanted.has(key))metadata[key]=selectedValue(type,key);else skipValue(type);}
  if(alignment<1||alignment>4096||(alignment&(alignment-1)))throw Error("GGUF 对齐值无效");
  const names=new Set(),tensors=[];
  for(let i=0;i<tensorCount;i++){
    const name=str(),dimCount=u32();if(names.has(name)||dimCount<1||dimCount>4)throw Error("GGUF 张量描述无效");names.add(name);
    const dimensions=Array.from({length:dimCount},u64);if(dimensions.some(n=>n<1))throw Error("GGUF 张量维度无效");
    const type=u32(),offset=u64();if(offset%alignment)throw Error("GGUF 张量偏移未对齐");
    tensors.push({name,dimensions,type,offset});
  }
  const dataStart=Math.ceil(p/alignment)*alignment;if(dataStart>bytes.length)throw Error("GGUF 数据偏移无效");
  for(const t of tensors){
    t.byteOffset=dataStart+t.offset;if(!Number.isSafeInteger(t.byteOffset)||t.byteOffset>=bytes.length)throw Error("GGUF 张量越界");
    if(t.type===Q8_0){const [cols,...rest]=t.dimensions;const elements=rest.reduce((a,b)=>a*b,cols);if(cols%32||!Number.isSafeInteger(elements))throw Error("Q8_0 张量维度错误");t.byteLength=elements/32*34;if(t.byteLength>bytes.length-t.byteOffset)throw Error("Q8_0 张量大小越界");}
  }
  return {version,alignment,dataStart,tensorCount,metadataCount,tensors,metadata};
}
export function halfToFloat(bits){const sign=(bits&0x8000)?-1:1,exp=(bits>>10)&31,f=bits&1023;return exp===31?(f?NaN:sign*Infinity):exp===0?sign*f*2**-24:sign*(1+f/1024)*2**(exp-15);}
// GGML Q8_0 is exactly 34 bytes/block: little-endian IEEE half scale + 32 i8.
// Convert into separate GPU storage buffers; conversion preserves every int8
// and exactly expands each finite binary16 scale into binary32.
export function extractQ8Matrix(bytes,tensor){
  if(tensor.type!==Q8_0||tensor.dimensions.length!==2)throw Error("需要二维 GGML Q8_0 权重矩阵");
  const [cols,rows]=tensor.dimensions,blocks=rows*cols/32;
  if(!Number.isSafeInteger(blocks)||cols%32||!Number.isSafeInteger(tensor.byteOffset)||tensor.byteOffset<0||blocks*34>bytes.length-tensor.byteOffset||rows*cols>16*1024*1024)throw Error("Q8_0 矩阵超出探针安全范围");
  const v=new DataView(bytes.buffer,bytes.byteOffset+tensor.byteOffset,blocks*34),packed=new Uint32Array(blocks*8),scales=new Float32Array(blocks),input=new Float32Array(cols);
  for(let b=0;b<blocks;b++){const p=b*34;scales[b]=halfToFloat(v.getUint16(p,true));if(!Number.isFinite(scales[b]))throw Error("Q8_0 scale 非有限值");for(let k=0;k<8;k++)packed[b*8+k]=v.getUint32(p+2+k*4,true);}
  // Deterministic bounded input vector, not a claimed model activation.
  for(let i=0;i<cols;i++)input[i]=Math.sin(i*.11)*.25;
  return {rows,cols,block:32,packed,scales,input};
}

// Bounded little-endian F32 extraction for known backbone vectors/matrices.
export function extractF32Tensor(bytes,tensor){
  const n=tensor.dimensions.reduce((a,b)=>a*b,1);
  if(tensor.type!==0||!Number.isSafeInteger(n)||n<1||n>16*1024*1024||!Number.isSafeInteger(tensor.byteOffset)||tensor.byteOffset<0||n*4>bytes.length-tensor.byteOffset)throw Error("无效 F32 张量："+tensor.name);
  const v=new DataView(bytes.buffer,bytes.byteOffset+tensor.byteOffset,n*4),result=new Float32Array(n);
  for(let i=0;i<n;i++){result[i]=v.getFloat32(i*4,true);if(!Number.isFinite(result[i]))throw Error("F32 张量含非有限值："+tensor.name);}
  return result;
}
