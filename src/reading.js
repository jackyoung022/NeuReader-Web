// Standalone punctuation, emoji, decorative rules and whitespace are retained
// in the displayed book but are not utterances. Letters and numbers remain
// eligible (including Han, non-Latin letters, and numbers with punctuation).
export const isSpeakableText=text=>typeof text==="string"&&/[\p{L}\p{N}]/u.test(text);
export function nextSpeakableIndex(items,start=0){for(let i=Math.max(0,start);i<items.length;i++)if(isSpeakableText(typeof items[i]==="string"?items[i]:items[i]?.text))return i;return -1;}
export function nextSpeakableTexts(items,start=0,limit=2){const result=[];for(let i=Math.max(0,start);i<items.length&&result.length<limit;i++){const text=typeof items[i]==="string"?items[i]:items[i]?.text;if(isSpeakableText(text))result.push(text);}return result;}
export function language(text){return /\p{Script=Han}/u.test(text)?"zh-CN":/\p{Script=Hiragana}|\p{Script=Katakana}/u.test(text)?"ja-JP":/\p{Script=Hangul}/u.test(text)?"ko-KR":"en-US";}
export function splitText(text,max=110){
  const ranges=[];let start=0;
  const emit=end=>{const value=text.slice(start,end).trim();if(value)ranges.push(value);start=end;};
  for(let i=0;i<text.length;i++){
    const c=text[i],punct=/[。！？!?；;\n]/.test(c)||(c==="."&&(!text[i+1]||/\s/.test(text[i+1])));
    if(punct){emit(i+1);continue;}
    if(i-start+1>=max&&!/[\uD800-\uDBFF]/.test(c)){
      const tail=text.slice(start,i+1),near=Math.max(tail.lastIndexOf(" "),tail.lastIndexOf("，"),tail.lastIndexOf(","));
      emit(near>max*.55?start+near+1:i+1);
    }
  }
  emit(text.length);return ranges;
}
export function prepareBook(book){
  let weight=0;const all=[];
  const chapters=book.chapters.map((chapter,ci)=>{
    const items=[];const blocks=chapter.blocks.map((block,bi)=>{
      const begin=items.length;
      for(const text of splitText(block.text)){
        const size=readingWeight(text),item={text,speakable:isSpeakableText(text),chapter:ci,block:bi,blockKind:block.kind??"p",index:items.length,global:all.length,offset:weight,weight:size};
        weight+=size;items.push(item);all.push(item);
      }
      return {...block,begin,end:items.length};
    });
    return {...chapter,items,blocks};
  });
  const pauseTailMs=new Float64Array(all.length);let next=null,total=0;
  for(let i=all.length-1;i>=0;i--){
    if(all[i].speakable){total+=readingPause(all[i],next).ms;next=all[i];}
    pauseTailMs[i]=total;
  }
  return {...book,chapters,all,weight,pauseTailMs};
}
export function readingWeight(text){if(!isSpeakableText(text))return 0;const han=(text.match(/\p{Script=Han}|[\u3040-\u30ff\uac00-\ud7af]/gu)||[]).length;return Math.max(1,han+(text.length-han)/3);}
export function progress(book,index,fraction=0,rate=1){
  const item=book.all[index],done=item?item.offset+item.weight*Math.min(1,Math.max(fraction,0)):book.weight;
  return {percent:book.weight?done/book.weight*100:0,seconds:(book.weight-done)*.28/rate};
}
export function timeLabel(seconds){const n=Math.ceil(seconds/60);return n<60?n+" 分钟":Math.floor(n/60)+" 小时 "+n%60+" 分钟";}
export function nextPosition(book,index,direction){return Math.min(Math.max(index+direction,0),book.all.length-1);}

// These are additional listening pauses after the model's own PCM. They do
// not enter the model/cache, and deliberately stay in real seconds at every speed.
export const PAUSE_PROFILES=Object.freeze({off:0,compact:.6,natural:1,relaxed:1.5});
export const NATURAL_PAUSE_MS=Object.freeze({continuation:120,clause:220,sentence:380,paragraph:850,heading:1050,chapter:1500});
export function pauseProfile(value){return Object.hasOwn(PAUSE_PROFILES,value)?value:"natural";}
export function readingPauseKind(previous,next){
  if(!previous||!next||!isSpeakableText(previous.text)||!isSpeakableText(next.text))return null;
  // One structural pause, never stack a sentence + paragraph + chapter gap.
  if(previous.chapter!==next.chapter)return "chapter";
  if(previous.block!==next.block){
    return previous.blockKind==="h"||next.blockKind==="h"?"heading":"paragraph";
  }
  // Ignore closing quotes/brackets so “你好。” is still a sentence boundary.
  const end=previous.text.trimEnd().replace(/["'”’」』】）》〉\])}]+$/u,"");
  if(/[。！？.!?…]$/u.test(end))return "sentence";
  if(/[，、；：,;:]$/u.test(end))return "clause";
  return "continuation"; // length-limited split, not a paragraph break
}
export function readingPause(previous,next,profile="natural"){
  const kind=readingPauseKind(previous,next),mode=pauseProfile(profile);
  return {kind,ms:kind?Math.round(NATURAL_PAUSE_MS[kind]*PAUSE_PROFILES[mode]):0,profile:mode};
}
// Selected text uses the same hierarchy where line breaks identify blocks.
// Do not change the book's original indices / segmentation or cache inputs.
export function prepareSelection(text){
  const blocks=text.split(/\r?\n+/).filter(Boolean).map(text=>({kind:"p",text}));
  return prepareBook({chapters:[{blocks}]}).all;
}
