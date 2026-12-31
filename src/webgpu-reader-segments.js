import {isSpeakableText} from "./reading.js";
import {alignTimings} from "./timing.js";
// Keep original UTF-16 offsets for the book/highlight/cache key. Prefer
// punctuation/whitespace; never split surrogate pairs, Latin words or a
// numeric literal. A pathological indivisible unit fails rather than drops text.
export function splitReaderRange(text,{start=0,end=text.length}={}){
  const part=text.slice(start,end),mid=part.length/2,points=[];
  const protectedSpans=[...part.matchAll(/(?:[0-9]+(?:[.,:/：-][0-9]+)*(?:(?:年|月|日|时|分|秒)[0-9]+)*(?:年|月|日|时|分|秒|元|度|%)?|[A-Za-z0-9]+(?:[.'’_-][A-Za-z0-9]+)*)/gu)].map(m=>[m.index,m.index+m[0].length]);
  const wordBoundaries=new Set();
  if(typeof Intl.Segmenter==="function")for(const w of new Intl.Segmenter("zh",{granularity:"word"}).segment(part))wordBoundaries.add(w.index+w.segment.length);
  const han=c=>/\p{Script=Han}/u.test(c),punct=c=>/[，。！？；：、,.!?;:\n]/u.test(c);
  let i=0;
  for(const c of part){
    i+=c.length;if(i>=part.length)break;
    const next=String.fromCodePoint(part.codePointAt(i)),prev=part.slice(0,i-c.length).at(-1)||"";
    const numericSep=/[.,:：，'’\-]/u.test(c)&&/\d/u.test(prev)&&/\d/u.test(next);
    // Do not split a Latin word, contraction, decimal, date or numeric run.
    if(protectedSpans.some(([a,b])=>i>a&&i<b)||numericSep||(!han(c)&&!han(next)&&/[\p{L}\p{N}'’.,:\-]/u.test(c)&&/[\p{L}\p{N}'’.,:\-]/u.test(next)&&!punct(c)))continue;
    let priority=punct(c)?1:/\s/u.test(c)?2:han(c)||han(next)?(wordBoundaries.has(i)?2.5:3):4;
    if(priority===4)continue;
    if(punct(next)&&!punct(c))continue;
    if(isSpeakableText(part.slice(0,i))&&isSpeakableText(part.slice(i)))points.push({i,score:Math.abs(i-mid)+priority*part.length*.2});
  }
  points.sort((a,b)=>a.score-b.score);
  if(!points.length)return null;
  const cut=start+points[0].i;
  return [{start,end:cut},{start:cut,end}];
}
export function fragmentNeedsSplit(prepared){return prepared.prompt.typicalFrames>44||prepared.prompt.wordCount>18;}
export function alignReaderFragment(text,prepared,generation,seconds,sourceOffset=0,audioOffset=0){
  const spoken=prepared.units.filter(u=>u.spoken),cut=generation.unitTiming[0].startSlot;
  if(spoken.length!==generation.unitTiming.length)throw Error("朗读单位与 GPU 事件时间戳不一致");
  const words=spoken.map((u,i)=>({text:u.text,start:(generation.unitTiming[i].startSlot-cut)*.02,end:(generation.unitTiming[i].endSlot-cut)*.02}));
  return {rawWordCount:words.length,timings:alignTimings(text,words,seconds).map(t=>({...t,at:t.at+sourceOffset,start:t.start+audioOffset,end:t.end+audioOffset}))};
}
