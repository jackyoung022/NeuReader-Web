// Round Float32 to IEEE binary16, round-to-nearest ties-to-even.
// Cache storage is packed u32 in WGSL so optional shader-f16 is not needed.
import {halfToFloat} from "./gguf-inspect.js";
const bits=new DataView(new ArrayBuffer(4));
export function floatToHalf(value){
  bits.setFloat32(0,value,true);const b=bits.getUint32(0,true),sign=(b>>>16)&0x8000,exp=(b>>>23)&255,frac=b&0x7fffff;
  if(exp===255)return sign|(frac?0x7e00:0x7c00);
  const e=exp-127+15;
  if(e>=31)return sign|0x7c00;
  if(e<-10)return sign;
  if(e<=0){const mant=frac|0x800000,shift=14-e;let q=mant>>>shift;const rem=mant-(q<<shift),mid=2**(shift-1);if(rem>mid||(rem===mid&&(q&1)))q++;return sign|q;}
  let q=frac>>>13;const rem=frac&8191;if(rem>4096||(rem===4096&&(q&1)))q++;
  return sign|((e<<10)+q);
}
export const roundHalf=value=>halfToFloat(floatToHalf(value));
