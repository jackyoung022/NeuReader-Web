// Replay already-produced chunks to a foreground streaming listener that joins
// an in-flight prefetch, followed by subsequent real PCM chunks in order.
export class PCMRelay {
  constructor(){this.parts=[];this.listeners=new Set();this.samples=0;this.promise=null;}
  publish(pcm,info){
    if(!(pcm instanceof Float32Array)||!pcm.length||this.samples+pcm.length>24000*31)throw Error("PCM 分块长度无效");
    this.samples+=pcm.length;this.parts.push({pcm,info});
    for(const listener of this.listeners)listener(pcm,info);
  }
  subscribe(listener){
    if(!listener)return ()=>{};
    for(const {pcm,info} of this.parts)listener(pcm,info);
    this.listeners.add(listener);return ()=>this.listeners.delete(listener);
  }
  async join(listener){const unsubscribe=this.subscribe(listener);try{return await this.promise;}finally{unsubscribe();}}
}
