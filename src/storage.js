const NAME="neureader-web-v1";
let dbPromise;
let audioQueue=Promise.resolve();
function db(){
  if(!dbPromise)dbPromise=new Promise((resolve,reject)=>{
    const req=indexedDB.open(NAME,2);
    req.onupgradeneeded=event=>{for(const store of ["books","progress","audio","models","settings"])if(!req.result.objectStoreNames.contains(store))req.result.createObjectStore(store);if(event.oldVersion===1)req.transaction.objectStore("audio").clear();};
    req.onsuccess=()=>{req.result.onversionchange=()=>{req.result.close();dbPromise=null;};resolve(req.result);};req.onerror=()=>{dbPromise=null;reject(req.error);};req.onblocked=()=>{dbPromise=null;reject(new Error("请关闭其他版本的 NeuReader 页面后重试"));};
  });
  return dbPromise;
}
async function access(store,mode,action){
  const conn=await db();return new Promise((resolve,reject)=>{
    const transaction=conn.transaction(store,mode),request=action(transaction.objectStore(store));
    transaction.oncomplete=()=>resolve(request?.result);transaction.onerror=()=>reject(transaction.error);transaction.onabort=()=>reject(transaction.error);
  });
}
export const get=(store,key)=>access(store,"readonly",s=>s.get(key));
export const put=(store,key,value)=>access(store,"readwrite",s=>s.put(value,key));
export const remove=(store,key)=>access(store,"readwrite",s=>s.delete(key));
export const all=(store)=>access(store,"readonly",s=>s.getAll());
export const clear=(store)=>{
  if(store!=="audio")return access(store,"readwrite",s=>s.clear());
  const pending=audioQueue.then(()=>access(store,"readwrite",s=>s.clear()));
  audioQueue=pending.catch(()=>{});return pending;
};
export async function fingerprint(bytes){const hash=await crypto.subtle.digest("SHA-256",bytes);return Array.from(new Uint8Array(hash),n=>n.toString(16).padStart(2,"0")).join("");}
async function audioMetadata(){
  const conn=await db();
  return new Promise((resolve,reject)=>{
    const records=[],tx=conn.transaction("audio","readonly"),req=tx.objectStore("audio").openCursor();
    req.onsuccess=()=>{const cursor=req.result;if(cursor){const {key,bytes,at}=cursor.value;records.push({key,bytes,at});cursor.continue();}};
    tx.oncomplete=()=>resolve(records);tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error);
  });
}
export function storeAudio(key,data,max=100*1024*1024){
  // Serialize writes/eviction so prefetch cannot race a clear. Never keep all PCM
  // records in a large getAll() result. Cache failures never prevent narration.
  const task=audioQueue.then(async()=>{
    if(data.pcm.byteLength>max)return;
    await put("audio",key,{key,data,bytes:data.pcm.byteLength,at:Date.now()});
    const records=(await audioMetadata()).sort((a,b)=>a.at-b.at);
    let size=records.reduce((sum,x)=>sum+x.bytes,0);
    for(const record of records){if(size<=max)break;await remove("audio",record.key);size-=record.bytes;}
  }).catch(()=>{});
  audioQueue=task;return task;
}

export function touchAudio(key){
  const task=audioQueue.then(async()=>{
    const conn=await db();return new Promise((resolve,reject)=>{const tx=conn.transaction("audio","readwrite"),s=tx.objectStore("audio"),q=s.get(key);q.onsuccess=()=>{if(q.result)s.put({...q.result,at:Date.now()},key);};tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error);});
  });audioQueue=task.catch(()=>{});return task;
}
