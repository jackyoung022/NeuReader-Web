// Source-aligned timestamps. Never guess character timings from audio length.
const han=/\p{Script=Han}/u;
const isHanText=t=>/^[\p{Script=Han}\p{Punctuation}\s]+$/u.test(t)&&han.test(t);
function clean(word){return word.normalize("NFC").toLowerCase().replace(/[^\p{L}\p{N}]/gu,"");}
export function alignTimings(text,words,duration){
  if(!Array.isArray(words)||!words.length||!Number.isFinite(duration))return [];
  const valid=words.every((w,i)=>typeof w.text==="string"&&Number.isFinite(w.start)&&Number.isFinite(w.end)&&w.start>=-1e-6&&w.end>Math.max(w.start,0)&&w.end<=duration+.05&&(!i||w.start>=words[i-1].start));
  if(!valid)return [];
  const chars=[...text.matchAll(/\p{Script=Han}/gu)];
  // Native Mandarin emits pinyin. Only map pure Han and one syllable per character.
  if(isHanText(text)&&chars.length===words.length&&words.every(w=>/^[a-züvɡ]+[1-5]?$/iu.test(w.text.normalize("NFD").replace(/[\p{M}\p{Punctuation}]/gu,"")))){
    return words.map((w,i)=>({start:Math.max(0,w.start),end:Math.min(w.end,duration),at:chars[i].index,len:chars[i][0].length}));
  }
  // Literal word/character matches, sequentially, including supplementary Unicode.
  const tokens=[...text.matchAll(/\p{Script=Han}|[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu)];
  if(tokens.length!==words.length||tokens.some((t,i)=>clean(t[0])!==clean(words[i].text)))return [];
  return words.map((w,i)=>({start:Math.max(0,w.start),end:Math.min(w.end,duration),at:tokens[i].index,len:tokens[i][0].length}));
}
export function timingAt(timings,seconds){
  let lo=0,hi=timings.length-1,result=null;
  while(lo<=hi){const mid=(lo+hi)>>1;if(timings[mid].start<=seconds){result=timings[mid];lo=mid+1;}else hi=mid-1;}
  return result&&seconds<result.end?result:null;
}
