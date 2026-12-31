// An intentional gap is measured by the Web Audio clock, not wall-clock
// setTimeout alone. Pause/resume freezes the gap; stop cancels it immediately.
export function createPlaybackGap(context,endAt,ms,{isPaused=()=>false,signal}={}){
  if(!context||!Number.isFinite(context.currentTime)||!Number.isFinite(endAt)||endAt<0||!Number.isFinite(ms)||ms<0||ms>10000)throw Error("无效朗读停顿时间");
  const target=endAt+ms/1000;let timer,closed=false,resolve,reject;
  const done=new Promise((yes,no)=>{resolve=yes;reject=no;});
  done.catch(()=>{});
  const abort=()=>signal?.reason??new DOMException("朗读已停止","AbortError");
  function cleanup(){clearInterval(timer);signal?.removeEventListener("abort",onAbort);}
  function cancel(error=abort()){if(closed)return;closed=true;cleanup();reject(error);}
  function onAbort(){cancel(abort());}
  function tick(){
    if(closed)return;
    if(signal?.aborted){cancel(abort());return;}
    if(context.state==="closed"){cancel(Error("音频上下文已关闭"));return;}
    if(!isPaused()&&context.state==="running"&&context.currentTime>=target){
      closed=true;cleanup();resolve({target,endAt,ms,resumedAt:context.currentTime});
    }
  }
  signal?.addEventListener("abort",onAbort,{once:true});
  timer=setInterval(tick,20);tick();
  return {done,cancel,tick,target};
}
