// Audio cache identity must change when the WebGPU reader's sampling,
// segmentation, or decoder changes; it is independent of the WASM runtime.
import {fingerprint} from "./storage.js";
export const GPU_READER_VERSION="neutts-mini-webgpu-reader-v1";
export const GPU_READER_CAP=64;
export async function webgpuRuntimeIdentity(frontendIdentity){
  if(!/^[a-f0-9]{64}$/.test(frontendIdentity))throw Error("WebGPU 前处理身份无效");
  return fingerprint(new TextEncoder().encode(JSON.stringify([GPU_READER_VERSION,frontendIdentity])));
}
