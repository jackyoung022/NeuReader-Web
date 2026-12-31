// Deterministic extractive reading tools; no LLM, no network, no generated claims.
function terms(text){
  const lower=text.toLowerCase(),out=[];
  for(const match of lower.matchAll(/[a-z0-9]+|\p{Script=Han}+/gu)){
    const s=match[0];
    if(/^[a-z0-9]+$/.test(s)){if(s.length>2&&!["the","and","for","that","this","with","you","are","was","have","from"].includes(s))out.push(s);continue;}
    const chars=[...s];if(chars.length===1)out.push(s);
    else for(let i=0;i<chars.length-1;i++)out.push(chars[i]+chars[i+1]);
  }
  return out;
}
export function searchBook(book,query,limit=6){
  query=query.trim().toLowerCase().slice(0,120);if(!query)return [];
  const ts=[...new Set(terms(query))];
  const hits=[];
  for(const item of book.all){
    const text=item.text.toLowerCase(),score=(text.includes(query)?10:0)+ts.reduce((s,t)=>s+(text.includes(t)?1:0),0);
    if(score>0)hits.push({item,score});
  }
  return hits.sort((a,b)=>b.score-a.score||a.item.global-b.item.global).slice(0,limit).map(x=>x.item);
}
export function extractChapter(chapter,limit=4){
  const items=chapter.items.filter(i=>i.text!==chapter.title&&i.text.length>=12);
  if(items.length<=limit)return items;
  const freq=new Map();
  const analyzed=items.map(item=>{const tokens=[...new Set(terms(item.text))];for(const token of tokens)freq.set(token,(freq.get(token)||0)+1);return {item,tokens};});
  return analyzed.map(({item,tokens},i)=>({item,score:tokens.reduce((sum,t)=>sum+(freq.get(t)>1?Math.log(freq.get(t)):0),0)/Math.sqrt(Math.max(1,tokens.length))+(i===0?.75:0)}))
    .sort((a,b)=>b.score-a.score||a.item.global-b.item.global).slice(0,limit).map(x=>x.item).sort((a,b)=>a.global-b.global);
}
