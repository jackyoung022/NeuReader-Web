// The CLI checks real browser evidence, not merely a pass flag.
import {MODEL_REVISION} from "./model.js";
import {PROMPT_TEXT,PROMPT_VOICE} from "./prompt-conditioning.js";
import {FLOW_TOLERANCE} from "./flow-reference.js";
import {DECODER_TOLERANCE} from "./decoder-reference.js";
import {TimedGrammar,FRAME,EOS,SPEECH_SEED,planReferenceGap} from "./speech-generation.js";
const names=["frames","input","upsample","tf0","tf1","transformer","conv0","stage0","stage1","stage2","stage3","pcm"];
const finite=(r,tol)=>r&&[r.maxError,r.maxRef,r.relativeL2].every(Number.isFinite)&&r.maxError>=0&&r.maxRef>=0&&r.relativeL2>=0&&r.maxError<=tol*(1+r.maxRef)&&r.relativeL2<=tol;
export function validateSpeechReport(r,identity){
  if(r.status!=="pass"||r.kind!=="neutts-webgpu-zh-end-to-end"||r.backend!=="webgpu"||r.modelInference!==true||r.linguisticSpeech!==true||r.modelRevision!==MODEL_REVISION||r.frontendIdentity!==identity||r.frontendBackend!=="official-wasm-text-and-voice-only"||r.acousticBackend!=="webgpu"||r.decoderBackend!=="webgpu"||r.adapter?.isFallbackAdapter!==false||r.language!=="zh"||r.voice!==PROMPT_VOICE||r.text!==PROMPT_TEXT||r.wordCount!==9||r.eos!==true||r.seed!==SPEECH_SEED||r.settings?.durationFloor!==8||r.settings?.flowSteps!==4||r.settings?.voiceGuidance!==.3||r.settings?.textGuidance!==1||r.streaming!==false||r.production!==false||r.cap!==64||!Number.isInteger(r.frameCount)||r.frameCount<1||r.frameCount>=r.cap||!Number.isInteger(r.flowCount)||r.flowCount<1||!Array.isArray(r.stream)||!Array.isArray(r.unitTiming)||r.unitTiming.length!==9||!Number.isInteger(r.refGap?.pause)||r.refGap.pause<0||r.frameCount!==r.refGap.pause+r.flowCount||r.stream.length>4*r.cap||r.warmFrames!==Math.min(72,r.voiceFrames)||r.seanetWarmFrames!==Math.min(r.warmFrames,10)||r.decoderWindow!==96||r.sampleRate!==24000||r.untrimmedSamples!==r.frameCount*1920||r.samples!==r.untrimmedSamples-r.trimSamples||r.samples<=0||!Number.isFinite(r.rms)||!Number.isFinite(r.peak)||r.seconds!==r.samples/24000||!(r.rms>1e-5)||!(r.peak>0&&r.peak<=1.000001)||!finite(r.firstFlowCheck,FLOW_TOLERANCE)||r.validation?.length!==names.length||r.validation.some((v,i)=>v.name!==names[i]||!finite(v,DECODER_TOLERANCE))||![r.frontendMs,r.setupMs,r.prefillMs,r.generationMs,r.decoderMs,r.firstMs,r.computeMs,r.rtf,r.coldRTF,r.cpuReferenceMs].every(v=>Number.isFinite(v)&&v>0))throw Error("WebGPU 中文端到端报告无效或未达到硬件 GPU 验收条件");
  // Replay event timing from the recorded sampled classes to verify the
  // sequence actually obeys the reference-gap plan and reached EOS.
  const g=new TimedGrammar(r.wordCount,r.refGap.until,r.settings.durationFloor);let frames=0;
  if(!Number.isInteger(r.refGap.gap)||r.refGap.gap<0||r.refGap.gap>100)throw Error("参考间隔非法");
  const plan=planReferenceGap({referenceFrames:r.prefillReferenceFrames,endSlot:r.endSlot},{frames:r.voiceFrames},r.refGap.gap,r.cap);
  if(JSON.stringify(plan)!==JSON.stringify(r.refGap)||r.stream.slice(0,plan.pause).some(cls=>cls!==-1))throw Error("参考间隔重建不一致");
  for(const cls of r.stream){if(cls===EOS||cls===FRAME)throw Error("事件流非法编码");const event=cls===-1?FRAME:cls;g.advance(event,frames);if(event===FRAME)frames++;}
  g.advance(EOS,frames);
  if(frames!==r.frameCount||JSON.stringify(g.timing)!==JSON.stringify(r.unitTiming)||r.trimSamples!==g.timing[0].startSlot*480)throw Error("语音事件时间与实际 PCM 不匹配");
  return r;
}
