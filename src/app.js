import {openEbook} from "./ebook.js";
import {prepareBook,progress,timeLabel,nextPosition,language,isSpeakableText,nextSpeakableIndex,nextSpeakableTexts,readingPause,prepareSelection,pauseProfile,PAUSE_PROFILES,NATURAL_PAUSE_MS} from "./reading.js";
import {all,get,put,remove,clear,fingerprint} from "./storage.js";
import {NeuralSpeech} from "./engines.js";
import {mobilePlatform} from "./mobile-playback.js";
import {audioOutputLabel,boundedCheck,checkDeviceCapabilities} from "./device-diagnostics.js";
import {probeNeuTTSWebGPU} from "./webgpu-probe.js";
import {runtimeMode,supportsThreads,fetchModeManifest,recommendedMode} from "./runtime-config.js";
import {MODEL_BYTES,MODEL_REVISION,RUNTIME_VERSION,VOICES,modelStatus,downloadModels,saveAsset,removeModels} from "./model.js";
import {pcm16,wavBlob,MAX_WAV_BYTES,silence16} from "./wav.js";
import {searchBook,extractChapter} from "./assistant.js";
const $=id=>document.getElementById(id);
const make=(tag,klass,text)=>{const e=document.createElement(tag);if(klass)e.className=klass;if(text!==undefined)e.textContent=text;return e;};
const sample={id:"demo",format:"示例",title:"慢读的练习",author:"NeuReader 示例",cover:null,chapters:[
  {id:"intro",title:"开始慢读",blocks:[
    {kind:"h",text:"开始慢读"},
    {kind:"p",text:"阅读不必总是赶路。翻开一本书，把注意力放在眼前的文字，让思绪随着句子缓缓前行。遇到喜欢的段落，不妨停一停。"},
    {kind:"p",text:"点击正文中的任意一段，即可选择朗读的位置。双击开始播放，或者使用底部播放器。声音会与你一起向前；读过的位置会保留在这个浏览器中。"},
    {kind:"p",text:"试着把一本书读成自己的节奏。清晨、通勤途中，或是睡前的十分钟，都可以成为安静的阅读时光。"}
  ]},{id:"english",title:"An English reading",blocks:[
    {kind:"h",text:"A quiet morning"},
    {kind:"p",text:"The morning light falls across the desk. I open a book and read a few lines, listening closely to the rhythm of each sentence. There is no need to hurry."},
    {kind:"p",text:"A good reader stays curious. Some days we read to discover something new. Other days we return to a familiar page, simply because its words make us feel at home."},
    {kind:"p",text:"Take a moment to pause, breathe, and begin again."}
  ]}
]};
let books=new Map(),book=null,index=0,chapter=0,phase="idle",generation=0,fraction=0,bookmarkList=[],segmentNodes=new Map(),sleepTimer=0,sleepDeadline=0,selectionMode=false;
let storageOK=true,toastTimer;
let highlightedNode=null,highlightedIndex=-1,highlightedAt=-2,highlightedLen=0;
let busy=false,modelController=null,taskGeneration=0,initialModeSelected=false;
let preparation=null,preparationError="",showPreparationProgress=false;
let modelReady=null,runtimeAvailable={wasm:null,"wasm-mt2":null,"wasm-mt4":null,webgpu:null};
const platform=mobilePlatform(),lookahead=platform==="desktop"?2:3;
// This is a synchronous routing decision, not a GPU or model readiness test.
$("audio-output-status").textContent=audioOutputLabel(platform);
const neural=new NeuralSpeech(message=>{if(!preparation&&phase!=="paused")status(message);},{platform,onInterruption:message=>{
  if(phase!=="idle"){phase="paused";status(message);updateControls();}
}});
function activeEngine(){return neural;}
function status(message){
  $("status").textContent=message;
  $("settings-status").textContent=message;
}
function toast(message){
  clearTimeout(toastTimer);
  if($("settings-dialog").open){
    $("settings-status").textContent=message;$("settings-status").hidden=false;
    $("toast").hidden=true;
  }else{$("toast").textContent=message;$("toast").hidden=false;}
  toastTimer=setTimeout(()=>{$("toast").hidden=true;if(!busy)$("settings-status").hidden=true;},4200);
}
async function safe(p){try{return await p;}catch{storageOK=false;return undefined;}}
function savePosition(){if(book&&book.id){safe(put("progress",book.id,{index,bookmarks:bookmarkList}));}}
// The two tabsets retain every original control in the DOM; only the active
// panel is visible. The dialog provides native modal focus and Escape handling.
function bindTabs(selector,attribute){
  const tabs=[...document.querySelectorAll(selector)];
  function select(value,focus=false){
    const selected=tabs.find(tab=>tab.dataset[attribute]===value);
    if(!selected)return;
    for(const tab of tabs){
      const active=tab===selected;tab.setAttribute("aria-selected",String(active));tab.tabIndex=active?0:-1;
      $(tab.getAttribute("aria-controls")).hidden=!active;
    }
    if(attribute==="settingsTab")document.querySelector(".settings-content").scrollTop=0;
    if(focus)selected.focus();
    return selected;
  }
  tabs.forEach((tab,i)=>{
    tab.addEventListener("click",()=>select(tab.dataset[attribute]));
    tab.addEventListener("keydown",event=>{
      const direction=event.key==="ArrowRight"||event.key==="ArrowDown"?1:event.key==="ArrowLeft"||event.key==="ArrowUp"?-1:0;
      let next=direction?(i+direction+tabs.length)%tabs.length:event.key==="Home"?0:event.key==="End"?tabs.length-1:-1;
      if(next>=0){event.preventDefault();select(tabs[next].dataset[attribute],true);}
    });
  });
  return select;
}
const selectNav=bindTabs("[data-nav-tab]","navTab"),selectSettings=bindTabs("[data-settings-tab]","settingsTab");
const settingsDialog=$("settings-dialog"),mobileLayout=window.matchMedia("(max-width:760px)");
let settingsOpener=null;
function setSidebar(open){
  if(mobileLayout.matches){
    document.body.classList.toggle("mobile-sidebar-open",open);
    $("sidebar-backdrop").hidden=!open;
  }else document.body.classList.toggle("sidebar-closed",!open);
  $("toggle-side").setAttribute("aria-expanded",String(open));
}
function sidebarOpen(){return mobileLayout.matches?document.body.classList.contains("mobile-sidebar-open"):!document.body.classList.contains("sidebar-closed");}
function closeMobileSidebar(){if(mobileLayout.matches)setSidebar(false);}
function syncSidebar(){
  document.body.classList.remove("mobile-sidebar-open");
  $("sidebar-backdrop").hidden=true;
  $("toggle-side").setAttribute("aria-expanded",String(sidebarOpen()));
}
mobileLayout.addEventListener("change",syncSidebar);syncSidebar();
function showSettings(panel,opener=document.activeElement){
  $("audio-output-status").textContent=audioOutputLabel(platform);
  if(panel)selectSettings(panel);
  if(!settingsDialog.open){settingsOpener=opener;settingsDialog.showModal();}
}
function closeSettings(){if(settingsDialog.open)settingsDialog.close();}
$("open-settings").onclick=()=>showSettings();
$("reading-type").onclick=()=>showSettings("appearance");
$("all-chapters").onclick=()=>selectNav("toc",true);
$("shelf-import").onclick=()=>$("import-btn").click();
$("close-settings").onclick=closeSettings;
$("done-settings").onclick=closeSettings;
settingsDialog.addEventListener("close",()=>{if(settingsOpener?.isConnected&&!settingsOpener.hidden)settingsOpener.focus();else $("open-settings").focus();settingsOpener=null;});
$("model-setup").onclick=()=>showSettings("model");
$("sidebar-backdrop").onclick=()=>{closeMobileSidebar();$("toggle-side").focus();};
function needsModelSetup(){return !!preparationError||modelReady===false||runtimeAvailable[$("device").value]===false;}
function updateSetupPrompt(){
  if(preparation){
    $("model-setup").hidden=!showPreparationProgress;
    $("model-setup").textContent="查看模型准备进度";
    return;
  }
  $("model-setup").hidden=!needsModelSetup();
  if(preparationError){$("model-setup").textContent="模型尚未就绪 · 查看并重试";return;}
  $("model-setup").textContent=modelReady===false?"配置 NeuTTS":"配置推理后端";
}
function syncSelectionAction(){
  const selection=window.getSelection();
  const text=selection?.toString().trim();
  $("read-selection").hidden=!(text&&$("article").contains(selection.anchorNode)&&$("article").contains(selection.focusNode));
}
document.addEventListener("selectionchange",syncSelectionAction);
function currentPauseProfile(){return pauseProfile($("pause-profile").value);}
function updatePausePreview(){
  const factor=PAUSE_PROFILES[currentPauseProfile()];
  $("pause-preview").textContent=factor?["sentence","paragraph","chapter"].map((kind,i)=>["句间","段间","章间"][i]+" "+ +(NATURAL_PAUSE_MS[kind]*factor/1000).toFixed(3)+" 秒").join(" · "):"仅保留模型自身的停顿";
}
try{$("pause-profile").value=pauseProfile(localStorage.getItem("neureader-pause-profile"));}catch{}
updatePausePreview();
if(platform==="ios"){$("streaming").checked=false;$("streaming").disabled=true;$("streaming").parentElement.title="iOS 使用完整句子和原生音频播放，以保证扬声器输出。";}
function updateControls(){
  const loaded=!!neural.initialized&&neural.device===$("device").value&&!preparationError;
  $("download-model").disabled=busy||!!preparation||loaded||phase!=="idle";
  $("download-model").textContent=preparation?"正在准备模型…":preparationError?"重试下载与加载":loaded?"模型已就绪":"下载并加载模型";
  $("play").disabled=busy; $("export-chapter").disabled=busy||!!preparation||!book; $("play").textContent=phase==="playing"||phase==="loading"?"Ⅱ":"▶";
  $("play").title=phase==="playing"||phase==="loading"?"暂停":"播放";$("play").setAttribute("aria-label",$("play").title);
  $("stop").disabled=phase==="idle";$("stop").hidden=phase==="idle";$("prev").disabled=busy||!book||index===0;$("next").disabled=busy||!book||index>=book.all.length-1;
  $("read-selection").disabled=busy||!book;$("bookmark-btn").disabled=!book;
  $("now-title").textContent=book?.title||"准备阅读";
  const m=book?progress(book,index,fraction,+$("rate").value):{percent:0,seconds:0};
  $("percent").textContent=m.percent.toFixed(1)+"%";$("progress-bar").style.width=m.percent+"%";$("progress-bar").parentElement.setAttribute("aria-valuenow",m.percent.toFixed(1));
  $("remaining").textContent=book?"预计剩余 "+timeLabel(m.seconds+(book.pauseTailMs[index]??0)*PAUSE_PROFILES[currentPauseProfile()]/1000):"预计剩余 —";
  $("segment").textContent=book?`${Math.min(index+1,book.all.length)} / ${book.all.length} 段`:"—";
}
function stop(message="已停止",preserve=true){
  generation++;const was=phase;phase="idle";selectionMode=false;if(!preparation)neural.stop();fraction=0;status(message);if(preserve&&was!=="idle")savePosition();updateControls();highlight();
}
function renderBooks(){
  const list=$("book-list");list.replaceChildren();$("book-count").textContent=books.size+" 本";
  for(const b of books.values()){
    const row=make("div","book-row"+(book?.id===b.id?" selected":""));
    const button=make("button","book-card");button.type="button";
    const cover=make("div","book-cover");
    if(b.cover){const img=make("img");img.width=41;img.height=57;img.decoding="async";img.src=b.cover;img.alt="";cover.append(img);}else{cover.classList.add(b.id==="demo"?"demo-cover":"generic-cover");cover.append(make("span","cover-title",b.title.slice(0,16)),make("span","cover-format",b.format));}
    const description=make("div","book-meta");description.append(make("strong","",b.title),make("small","",b.author||b.format),make("small","muted",b.chapters.length+" 个章节"));
    button.append(cover,description);button.addEventListener("click",()=>{closeMobileSidebar();openBook(b.id);});
    row.append(button);
    if(b.id!=="demo"){
      const del=make("button","delete-book","×");del.title="移除图书";del.setAttribute("aria-label","移除 "+b.title);
      del.onclick=async()=>{if(busy)return;if(!confirm("从这个浏览器移除《"+b.title+"》及其阅读记录？原始文件不受影响。"))return;if(book?.id===b.id)stop();await safe(remove("books",b.id));await safe(remove("progress",b.id));books.delete(b.id);if(book?.id===b.id)await openBook("demo");else renderBooks();};row.append(del);
    }
    list.append(row);
  }
}
function renderToc(){
  const toc=$("toc"),nearby=$("nearby-chapters");
  toc.replaceChildren();nearby.replaceChildren();
  $("chapter-count").textContent=book?book.chapters.length+" 章":"";
  if(!book)return;
  const first=Math.max(0,Math.min(chapter-1,book.chapters.length-3));
  function chapterLink(ch,i){
    const button=make("button","toc-item"+(chapter===i?" active":""));
    const number=make("span","toc-number",String(i+1).padStart(2,"0"));
    number.setAttribute("aria-hidden","true");
    button.append(number,make("span","toc-title",ch.title));
    if(chapter===i)button.setAttribute("aria-current","location");
    button.title=ch.title;button.onclick=()=>{closeMobileSidebar();chooseChapter(i);};
    return button;
  }
  book.chapters.forEach((ch,i)=>{
    toc.append(chapterLink(ch,i));
    if(i>=first&&i<first+3)nearby.append(chapterLink(ch,i));
  });
}
function renderBookmarks(){
  const container=$("bookmarks");container.replaceChildren();
  if(!bookmarkList.length){container.append(make("p","hint","暂无书签"));return;}
  for(const [i,b] of bookmarkList.entries()){
    const row=make("div","bookmark-row");
    const button=make("button","bookmark-link",b.text);button.title=b.text;button.onclick=()=>{if(busy)return;closeMobileSidebar();stop("已定位书签");jump(b.index);};
    const del=make("button","delete-book","×");del.title="移除书签";del.onclick=()=>{bookmarkList.splice(i,1);savePosition();renderBookmarks();};
    row.append(button,del);container.append(row);
  }
}
function renderChapter(){
  const article=$("article");article.replaceChildren();segmentNodes.clear();highlightedNode=null;highlightedIndex=-1;highlightedAt=-2;highlightedLen=0;
  if(!book)return;
  const ch=book.chapters[chapter];
  $("book-crumb").textContent=book.title;$("chapter-crumb").textContent=" / "+ch.title;
  const banner=make("header","chapter-banner");
  const kicker=make("div","chapter-kicker",book.format+"  /  第 "+String(chapter+1).padStart(2,"0")+" 章");
  const heading=make("h1","",ch.title);
  banner.append(kicker,heading);article.append(banner);
  for(const block of ch.blocks){
    const p=make(block.kind==="h"?"h3":"p","paragraph");
    if(block.kind==="h"&&block.text===ch.title&&block.begin===0){
      // Keep title in the playback queue without repeating the same visible heading.
      heading.replaceChildren();for(let i=block.begin;i<block.end;i++)appendSegment(heading,ch.items[i],i>block.begin);continue;
    }
    for(let i=block.begin;i<block.end;i++)appendSegment(p,ch.items[i],i>block.begin);
    article.append(p);
  }
  $("chapter-nav").hidden=false;$("prev-chapter").disabled=chapter===0;$("next-chapter").disabled=chapter===book.chapters.length-1;
  renderToc();highlight();syncSelectionAction();
}
function appendSegment(parent,item,space){
  if(space&&isSpeakableText(item.text)&&language(item.text)!=="zh-CN")parent.append(document.createTextNode(" "));
  const span=make("span","read-segment",item.text);span.tabIndex=0;span.title="单击定位，双击朗读";
  span.addEventListener("click",()=>{if(busy||window.getSelection()?.toString().trim())return;stop("已定位，点击播放");jump(item.global,false);});
  span.addEventListener("dblclick",()=>{if(busy)return;window.getSelection()?.removeAllRanges();stop();jump(item.global,false);start();});
  span.addEventListener("keydown",e=>{if(e.key==="Enter"&&!busy){stop();jump(item.global,false);start();}});
  parent.append(span);segmentNodes.set(item.global,span);
}
function highlight(at=-1,len=0){
  const next=selectionMode?null:segmentNodes.get(index)||null;
  if(next===highlightedNode&&index===highlightedIndex&&at===highlightedAt&&len===highlightedLen)return;
  if(highlightedNode){
    highlightedNode.classList.remove("current");
    if(highlightedNode.querySelector("mark"))highlightedNode.textContent=book.all[highlightedIndex]?.text||highlightedNode.textContent;
  }
  highlightedNode=next;highlightedIndex=index;highlightedAt=at;highlightedLen=len;
  if(!next)return;
  const t=book.all[index].text;next.classList.add("current");
  if(at>=0&&len>0){
    const a=Math.min(t.length,at),b=Math.min(t.length,at+len);
    next.replaceChildren(document.createTextNode(t.slice(0,a)),make("mark","",t.slice(a,b)),document.createTextNode(t.slice(b)));
  }
}
function jump(i,scroll=true){
  if(!book)return;
  index=Math.max(0,Math.min(book.all.length-1,i));fraction=0;
  const nextChapter=book.all[index].chapter;
  if(chapter!==nextChapter){chapter=nextChapter;renderChapter();}
  highlight();updateControls();savePosition();
  if(scroll&&$("follow").checked)segmentNodes.get(index)?.scrollIntoView({block:"center",behavior:"smooth"});
}
let openId=0;
async function openBook(id){
  if(busy)return;const ticket=++openId;stop("正在打开图书");
  const data=books.get(id);if(!data)return;
  const saved=await safe(get("progress",id));if(ticket!==openId)return;
  book=prepareBook(data);try{localStorage.setItem("neureader-last-book",id);}catch{}bookmarkList=Array.isArray(saved?.bookmarks)?saved.bookmarks.filter(b=>Number.isInteger(b.index)&&b.index>=0&&b.index<book.all.length):[];
  index=Math.max(0,Math.min(book.all.length-1,Number.isInteger(saved?.index)?saved.index:0));chapter=book.all[index].chapter;fraction=0;
  const playerCover=$("player-cover");
  playerCover.classList.toggle("sample-art",id==="demo");playerCover.replaceChildren();
  if(data.cover){const image=make("img");image.width=39;image.height=46;image.decoding="async";image.alt="";image.src=data.cover;playerCover.append(image);}
  else if(id!=="demo")playerCover.textContent=data.title.slice(0,2);
  renderBooks();renderChapter();renderBookmarks();$("assistant-result").replaceChildren();updateControls();
  if(index>0)segmentNodes.get(index)?.scrollIntoView({block:"center"});else $("main").scrollTop=0;
  status("已就绪 · 点击正文选择位置");
}
function chooseChapter(c){if(busy||!book||c<0||c>=book.chapters.length)return;stop("已切换章节");jump(book.chapters[c].items[0].global,false);$("main").scrollTop=0;}
let importing=false;
async function importFiles(files){
  if(importing||busy)return;importing=true;$("import-btn").disabled=true;
  let last=null;
  try{for(const file of files){
    try{
      stop("正在本地解析 "+file.name+"…");if(file.size>100*1024*1024)throw new Error("文件超过 100 MB");
      const bytes=await file.arrayBuffer(),id=await fingerprint(bytes);
      if(!books.has(id)){
        const data=await openEbook(new Uint8Array(bytes),file.name.split(".").at(-1),{DOMParser,document,filename:file.name});
        const prepared=prepareBook(data);if(!prepared.all.length)throw new Error("文件没有可朗读文字");
        const value={id,...data};books.set(id,value);await safe(put("books",id,value));
      }
      last=id;toast("已导入 "+file.name);
    }catch(error){toast(file.name+"："+error.message);status("导入失败："+error.message);}
  }}finally{importing=false;$("import-btn").disabled=false;$("file-input").value="";renderBooks();}
  if(last){closeMobileSidebar();await openBook(last);}
  if(!storageOK)toast("浏览器存储不可用，图书仅保留在当前页面。");
}
function updateEngineDescription(){$("engine-description").textContent=($("device").value==="webgpu"?"WebGPU 实验后端 · 硬件 GPU 合成 + 官方 WASM 文本前处理；按短片段输出。失败不自动回退，可手动切换 WASM。":"中文 / 英文 · NeuTTS 本地 WASM，不使用其他模型或系统语音。")+(platform==="ios"?" · iOS 原生媒体输出":platform==="android"?" · 移动端连续缓冲":"");}
function settings(){return {voice:$("voice").value,language:$("language").value,device:$("device").value,streaming:platform!=="ios"&&$("streaming").checked};}
function options(text,token){
  return {...settings(),rate:+$("rate").value,onBuffering:buffering=>{if(generation===token&&phase!=="paused")status(buffering?"设备正在补充音频缓冲…":"正在朗读 · NeuTTS 分块");},onBoundary:(at,len,ratio)=>{
    if(generation!==token||selectionMode)return;
    fraction=ratio;highlight(at,len);updateControls();
  },onPlaying:data=>{if(generation===token&&phase!=="paused"){phase="playing";if(data?.metrics)$("inference-status").textContent=(data.metrics.backend==="webgpu"?"WebGPU":"WASM")+(data.cacheHit?" · 缓存":" 已生成音频")+(Number.isFinite(data.metrics.rtf)?" · RTF "+data.metrics.rtf.toFixed(2):"");const backend=$("device").value==="webgpu"?"WebGPU":"WASM";status("正在朗读 · NeuTTS"+(data?.cacheHit?" · 缓存":data?.streaming?" · 分块 "+backend:" · "+backend));updateControls();}}};
}
async function waitForReadingPause(engine,previous,next,played,token){
  if(token!==generation||!next)return;
  const gap=readingPause(previous,next,currentPauseProfile());
  if(gap.ms&&phase!=="paused"){
    const labels={continuation:"短暂停顿",clause:"分句停顿",sentence:"句间停顿",paragraph:"段落停顿",heading:"标题停顿",chapter:"章节停顿"};
    status(labels[gap.kind]+" · 即将继续");
  }
  await engine.waitForGap(played.endAt,gap.ms);
}
async function start(selection=null){
  if(!book||busy)return;
  if(preparation){
    showPreparationProgress=true;updateSetupPrompt();
    toast("朗读模型正在后台准备，可以继续阅读，稍后再点播放。");return;
  }
  if(needsModelSetup()){showSettings("model");status(preparationError||"请先配置本地 NeuTTS");return;}
  initialModeSelected=true;stop("准备朗读…",false);
  const token=++generation;selectionMode=!!selection;const engine=activeEngine();
  phase="loading";updateControls();
  try{
    await engine.unlock();if(token!==generation)return;
    if(selection){
      phase="playing";status("正在朗读选区");updateControls();
      // Bound utterances to the same size as book segments.
      const parts=prepareSelection(selection).filter(item=>item.speakable);if(!parts.length){phase="idle";selectionMode=false;status("选区只有标点或符号，无需朗读");updateControls();highlight();return;}
      if(platform!=="desktop")await engine.prepareMobileLead(nextSpeakableTexts(parts,0,lookahead),options(parts[0].text,token),()=>{if(token===generation&&phase!=="paused")status("正在准备连续朗读缓冲…");});
      for(let i=0;i<parts.length;i++){
        if(token!==generation)return;
        const item=parts[i],config=options(item.text,token),onPlaying=config.onPlaying;
        config.onPlaying=data=>{onPlaying(data);if(token===generation)engine.prefetchWindow(nextSpeakableTexts(parts,i+1,lookahead),config);};
        const played=await engine.speak(item.text,config);
        await waitForReadingPause(engine,item,parts[i+1],played,token);
      }
    }else{
      if(platform!=="desktop")await engine.prepareMobileLead(nextSpeakableTexts(book.all,index,lookahead),options(book.all[index]?.text,token),()=>{if(token===generation&&phase!=="paused")status("正在准备连续朗读缓冲…");});
      while(token===generation){
        const readable=nextSpeakableIndex(book.all,index);
        if(readable<0){index=Math.max(0,book.all.length-1);fraction=1;phase="idle";selectionMode=false;if(book.all[index]&&book.all[index].chapter!==chapter){chapter=book.all[index].chapter;renderChapter();}highlight();savePosition();status("后续无可朗读文字，已完成");updateControls();return;}
        if(readable!==index){index=readable;fraction=0;if(book.all[index].chapter!==chapter){chapter=book.all[index].chapter;renderChapter();}}
        const item=book.all[index];if(!item)break;
        if(phase!=="paused")phase="loading";
        fraction=0;highlight();updateControls();savePosition();
        if($("follow").checked)segmentNodes.get(index)?.scrollIntoView({block:"center",behavior:"smooth"});
        if(phase!=="paused")status("正在查找缓存或合成 · NeuTTS…");
        const config=options(item.text,token);
        // Start the next request only once the current PCM starts playing.
        const onPlaying=config.onPlaying;
        config.onPlaying=data=>{onPlaying(data);if(token===generation)engine.prefetchWindow(nextSpeakableTexts(book.all,index+1,lookahead),config);};
        const played=await engine.speak(item.text,config);
        if(token!==generation)return;
        const next=nextSpeakableIndex(book.all,index+1);
        if(next<0){
          index=book.all.length-1;fraction=1;phase="idle";
          if(book.all[index].chapter!==chapter){chapter=book.all[index].chapter;renderChapter();}
          highlight();savePosition();status("全书朗读完成");updateControls();return;
        }
        await waitForReadingPause(engine,item,book.all[next],played,token);
        if(token!==generation)return;
        index=next;fraction=0;
        if(book.all[index].chapter!==chapter){chapter=book.all[index].chapter;renderChapter();}
      }
    }
    if(token===generation){phase="idle";selectionMode=false;status("朗读完成");updateControls();highlight();}
  }catch(error){if(token===generation){phase="idle";selectionMode=false;status(error.message);toast(error.message);updateControls();highlight();}}
}
function togglePlayback(){
  if(busy)return;
  if(phase==="idle"){start();return;}
  if(phase==="paused"){phase="playing";status("继续朗读");activeEngine().resume();}
  else{activeEngine().pause();phase="paused";status("已暂停");}
  updateControls();
}
function updateVoices(){
  const select=$("voice"),old=select.value;select.replaceChildren();
  const append=(value,label)=>{const opt=make("option","",label);opt.value=value;select.append(opt);};
  append("","自动匹配官方音色");
  const labels={mei:"Mei · 中文",wei:"Wei · 中文",hao:"Hao · 中文",amelia:"Amelia · English",oscar:"Oscar · English"};
  const lang=$("language").value;
  for(const voice of lang==="auto"?Object.values(VOICES).flat():VOICES[lang])append(voice,labels[voice]);
  if([...select.options].some(o=>o.value===old))select.value=old;
}
$("import-btn").onclick=()=>$("file-input").click();
$("file-input").onchange=e=>importFiles([...e.target.files]);
$("dropzone").ondragover=e=>{e.preventDefault();if(!busy&&!importing)$("dropzone").classList.add("dragging");};
$("dropzone").ondragleave=()=>$("dropzone").classList.remove("dragging");
$("dropzone").ondrop=e=>{e.preventDefault();$("dropzone").classList.remove("dragging");importFiles([...e.dataTransfer.files]);};
$("play").onclick=togglePlayback;$("stop").onclick=()=>stop();
$("prev").onclick=()=>{const playing=phase!=="idle";stop();jump(nextPosition(book,index,-1));if(playing)start();};
$("next").onclick=()=>{const playing=phase!=="idle";stop();jump(nextPosition(book,index,1));if(playing)start();};
$("prev-chapter").onclick=()=>chooseChapter(chapter-1);$("next-chapter").onclick=()=>chooseChapter(chapter+1);
$("language").onchange=()=>{stop("语言已切换");updateVoices();};
$("voice").onchange=()=>stop("声音已切换");
$("device").onchange=()=>{
  initialModeSelected=true;stop("后端已切换");neural.disposeWorker();
  updateEngineDescription();updateModelControls();
  try{localStorage.setItem("neureader-device",$("device").value);}catch{}
  if(modelReady)void prepareModel();
};
$("rate").oninput=()=>{$("rate-value").textContent=(+$("rate").value).toFixed(2).replace(/0$/,"")+"×";updateControls();};
$("rate").onchange=()=>{if(phase!=="idle")stop("语速已更新，点击继续");};
$("pause-profile").onchange=()=>{try{localStorage.setItem("neureader-pause-profile",currentPauseProfile());}catch{}updatePausePreview();updateControls();};
$("read-selection").onpointerdown=e=>e.preventDefault();$("read-selection").onmousedown=e=>e.preventDefault();$("read-selection").onclick=()=>{
  const s=window.getSelection();const text=s?.toString().trim();
  if(!text||!$("article").contains(s.anchorNode)||!$("article").contains(s.focusNode)){toast("请先选中正文中的文字");return;}
  start(text.slice(0,20000));
};
$("bookmark-btn").onclick=()=>{if(!book)return;if(bookmarkList.some(b=>b.index===index)){toast("此处已有书签");return;}bookmarkList.push({index,text:book.all[index].text.slice(0,45),at:Date.now()});savePosition();renderBookmarks();toast("书签已保存");};
$("clear-cache").onclick=async()=>{if(!busy&&confirm("清除本地 NeuTTS 生成的音频缓存？")){stop("正在清理音频缓存");try{neural.clearReadyAudio();await clear("audio");toast("已清除 NeuTTS 音频缓存");}catch{toast("无法访问音频缓存");}}};
$("sleep").onchange=()=>{clearTimeout(sleepTimer);const minutes=+$("sleep").value;sleepDeadline=minutes?Date.now()+minutes*60000:0;
  if(minutes)sleepTimer=setTimeout(()=>{stop("睡眠定时结束");sleepDeadline=0;$("sleep").value="0";},minutes*60000);};
setInterval(()=>{$("sleep-status").textContent=sleepDeadline?"将在 "+Math.max(0,Math.ceil((sleepDeadline-Date.now())/60000))+" 分钟后停止":"";},1000);
let font=21;
function setFont(value){
  font=Math.max(16,Math.min(32,value));document.body.style.setProperty("--font-size",font+"px");$("font-value").textContent=font;
  $("font-smaller").disabled=font===16;$("font-larger").disabled=font===32;
  try{localStorage.setItem("neureader-font-size",String(font));}catch{}
}
function setTheme(night){
  document.body.classList.toggle("night",night);$("theme-btn").setAttribute("aria-checked",String(night));$("theme-btn").textContent=night?"开启":"关闭";
  document.querySelector('meta[name="theme-color"]').content=night?"#162c2b":"#dce9e4";
  try{localStorage.setItem("neureader-theme",night?"night":"light");}catch{}
}
try{const saved=Number(localStorage.getItem("neureader-font-size"));if(saved>=16&&saved<=32)setFont(saved);setTheme(localStorage.getItem("neureader-theme")==="night");}catch{}
$("font-smaller").onclick=()=>setFont(font-1);
$("font-larger").onclick=()=>setFont(font+1);
$("theme-btn").onclick=()=>setTheme(!document.body.classList.contains("night"));
$("toggle-side").onclick=()=>setSidebar(!sidebarOpen());
$("home").onclick=e=>{e.preventDefault();setSidebar(true);selectNav("library");$("sidebar").scrollTop=0;};
document.addEventListener("keydown",e=>{
  if(e.key==="Escape"&&!settingsDialog.open&&mobileLayout.matches&&sidebarOpen()){closeMobileSidebar();$("toggle-side").focus();return;}
  if(e.code==="Space"&&!settingsDialog.open&&!/INPUT|SELECT|BUTTON|TEXTAREA|A/.test(e.target.tagName)&&!e.target.closest(".read-segment")){e.preventDefault();togglePlayback();}
});
$("wasm-status").textContent=typeof WebAssembly==="object"?"支持":"不可用";
$("thread-status").textContent=supportsThreads()?"支持 · 检查运行组件中":"无跨域隔离";
$("gpu-probe").onclick=()=>task("正在验证 NeuTTS 真实权重 WebGPU 算子…",async signal=>{
  neural.disposeWorker();
  const node=$("gpu-probe-result");node.replaceChildren(make("p","hint","读取本地授权权重并验证五个真实 Q8_0 张量…"));
  try{
    const report=await probeNeuTTSWebGPU(message=>{status(message);node.textContent=message;},signal);signal.throwIfAborted();
    node.replaceChildren(make("strong","",`真实 NeuTTS 权重算子 ${report.results.length}/5 通过 · ${report.adapter.isFallbackAdapter===true?"软件适配器":report.adapter.isFallbackAdapter===false?"非 fallback 适配器":"适配器类型未披露"}`));
    for(const r of report.results){const row=make("div","benchmark-row");row.append(make("span","",r.tensor),make("span","",`${r.rows}×${r.cols} · ${r.medianMs.toFixed(2)} ms · 读回 ${r.medianReadbackMs.toFixed(2)} ms`),make("span","",`相对 L2 ${r.relativeL2.toExponential(2)}`));node.append(row);}
    node.append(make("small","","真实 Q8_0 权重 + 受控输入向量；不是完整 NeuTTS GPU 推理或 RTF。"));await safe(put("settings","webgpu-probe",report));status("NeuTTS WebGPU 权重算子验证完成");
  }catch(error){node.textContent=signal.aborted?"已取消":"算子未通过："+error.message;throw error;}
});
const mb=n=>(n/1e6).toFixed(1)+" MB";
let modelRefreshVersion=0;
async function refreshModel(){
  const ticket=++modelRefreshVersion;
  // Model and quota reads are independent; a delayed estimate must not block
  // model download, settings, device checks, or the book list.
  await Promise.all([
    boundedCheck(()=>modelStatus(),10000).then(result=>{
      if(ticket!==modelRefreshVersion||busy||preparation)return;
      if(result.state==="ok"){
        const m=result.value;modelReady=m.ready;
        $("model-size").textContent=mb(m.bytes)+" / "+mb(MODEL_BYTES);
        $("model-progress").value=m.bytes/MODEL_BYTES;
        $("model-state").textContent=m.ready?(neural.initialized?"模型已就绪 · 两份权重已缓存":"两份官方 GGUF 已缓存"):"缺少模型，请下载或手动导入";
        $("model-files").replaceChildren(...m.files.map(file=>make("div","", (file.ready?"✓ ":"○ ")+(file.name.includes("backbone")?"Backbone":"Decoder")+" · "+mb(file.size))));
      }else if(result.state==="timeout"){$("model-state").textContent="读取模型缓存超时 · 未删除权重，请重试";}
      else{modelReady=false;$("model-state").textContent="浏览器存储不可用，无法持久化模型";}
      if(preparationError)$("model-state").textContent=preparationError;
      updateSetupPrompt();
    }),
    Promise.all([boundedCheck(()=>navigator.storage?.estimate?.(),4000),boundedCheck(()=>navigator.storage?.persisted?.(),4000)]).then(([quota,persistence])=>{
      if(ticket!==modelRefreshVersion||busy)return;
      const estimate=quota.value,persisted=persistence.value;
      $("storage-state").textContent=estimate?.quota?"站点存储约 "+mb(estimate.usage||0)+" / "+mb(estimate.quota)+" · "+(persisted?"持久存储":"可能被回收"):quota.state==="timeout"?"存储配额查询超时 · 不影响朗读":"存储配额未知";
      $("persist-storage").hidden=!!persisted||!navigator.storage?.persist;
    })
  ]);
}
let capabilityRun=null;
function refreshCapabilities(){
  if(capabilityRun)return capabilityRun;
  let preferred;try{preferred=localStorage.getItem("neureader-device");}catch{}
  let cpuDone=false,gpuDone=false;
  const updateBackend=()=>{
    const {wasm:single,"wasm-mt4":multi,webgpu:gpu}=runtimeAvailable;
    for(const option of $("device").options){if(option.value.startsWith("wasm-mt"))option.disabled=multi!==true;else if(option.value==="webgpu")option.disabled=gpu!==true;}
    // Never change the configured engine while audio is being generated or
    // played. A stored GPU preference waits only for the bounded GPU probe.
    if(!initialModeSelected&&phase==="idle"&&!busy&&cpuDone&&(preferred!=="webgpu"||gpuDone)&&(single||multi||gpu)){
      const recommended=recommendedMode({single,multi,gpu,cores:navigator.hardwareConcurrency,preferred});
      $("device").value=recommended;initialModeSelected=true;
      if(preferred&&preferred!==recommended)status("已保存的后端当前不可用，已选择同一 NeuTTS 的可用后端： "+recommended);
    }
    updateEngineDescription();updateSetupPrompt();
  };
  $("gpu-status").textContent=navigator.gpu?"检测中":"不可用";
  $("refresh-device").disabled=true;
  capabilityRun=checkDeviceCapabilities({nav:navigator,isolated:supportsThreads(),readManifest:(device,signal)=>fetchModeManifest(runtimeMode(device),RUNTIME_VERSION,MODEL_REVISION,{signal}),
    onCPU:({single,multi,isolated})=>{
      cpuDone=true;const singleOK=single.state==="ok",multiOK=multi.state==="ok",timedOut=single.state==="timeout"||multi.state==="timeout";
      runtimeAvailable.wasm=singleOK;runtimeAvailable["wasm-mt2"]=runtimeAvailable["wasm-mt4"]=multiOK;
      $("thread-status").textContent=multiOK?"2 / 4 线程可测试":!isolated?"无跨域隔离":multi.state==="timeout"?"组件检测超时":"支持 · 缺多线程组件";
      $("runtime-state").textContent=singleOK?(multiOK?"WASM 1 / 2 / 4 线程已部署":"WASM 单线程已部署"):(multiOK?"WASM 多线程已部署":timedOut?"运行组件检测超时 · 可重新检测":"缺少 WASM 运行组件");
      $("runtime-state").classList.toggle("available",singleOK||multiOK);updateBackend();
    },
    onAdapter:result=>{
      const available=result.state==="ok"&&!!result.value;
      $("gpu-status").textContent=available?"设备可用":result.state==="timeout"?"检测超时 · 可用 WASM":"不可用";
      $("gpu-dot").classList.toggle("unavailable",!available);
    },
    onGPU:result=>{gpuDone=true;runtimeAvailable.webgpu=result.available;updateBackend();}
  }).catch(()=>{$("gpu-status").textContent="检测异常 · 可重新检测";}).finally(()=>{capabilityRun=null;$("refresh-device").disabled=false;});
  return capabilityRun;
}
$("refresh-device").onclick=()=>{if(!busy){void refreshCapabilities();void refreshModel();}};
function updateModelControls(){
  for(const id of ["import-model","clear-model","benchmark","gpu-probe","device"])$(id).disabled=busy||!!preparation;
  $("cancel-preparation").hidden=!preparation;
  $("cancel-preparation").disabled=preparation?.signal.aborted??false;
  updateSetupPrompt();updateControls();
}
function setBusy(value){
  busy=value;if(value)modelRefreshVersion++;
  for(const id of ["clear-cache","language","voice","pause-profile","backup-progress","restore-progress","import-btn"])$(id).disabled=value;
  $("cancel-model").hidden=!value;$("cancel-task").hidden=!value;$("settings-status").hidden=!value;
  $("cancel-model").disabled=false;$("cancel-task").disabled=false;updateModelControls();
}
async function task(label,action){
  if(busy||preparation)return;
  stop(label);const token=++taskGeneration;setBusy(true);modelController=new AbortController();
  try{await action(modelController.signal,token);}
  catch(e){if(token===taskGeneration){const canceled=modelController?.signal.aborted;status(canceled?"任务已取消":e.message);if(!canceled)toast(e.message);}}
  finally{if(token===taskGeneration){modelController=null;setBusy(false);await refreshModel();}}
}
$("cancel-model").onclick=()=>{if(!modelController)return;modelController.abort();neural.stop();neural.disposeWorker();$("cancel-model").disabled=true;$("cancel-task").disabled=true;status("正在取消任务…");};
$("cancel-task").onclick=()=>$("cancel-model").click();
$("persist-storage").onclick=async()=>{try{const granted=await navigator.storage.persist();toast(granted?"已获持久存储许可":"浏览器未授予持久存储许可");await refreshModel();}catch{toast("无法申请持久存储");}};
async function prepareModel(){
  if(preparation||busy||phase!=="idle")return;
  const controller=new AbortController(),signal=controller.signal;
  preparation=controller;preparationError="";showPreparationProgress=false;
  $("model-state").textContent="正在检查本地模型…";
  updateModelControls();
  try{
    await downloadModels({signal,onProgress:(bytes,total,name)=>{
      if(signal.aborted)return;
      $("model-progress").value=bytes/total;
      $("model-size").textContent=mb(bytes)+" / "+mb(total);
      $("model-state").textContent="正在准备模型 · "+name;
    }});
    signal.throwIfAborted();modelReady=true;
    $("model-state").textContent="正在加载朗读模型…";
    if(!initialModeSelected||runtimeAvailable[$("device").value]!==true)await refreshCapabilities();
    signal.throwIfAborted();
    const device=$("device").value;
    if(!runtimeAvailable[device])throw Error("推理后端不可用，请检查运行组件或切换后端后重试。");
    await neural.initialize(device);
    signal.throwIfAborted();
    $("inference-status").textContent="已初始化 · 可开始实测";
    $("model-state").textContent="模型已就绪";
    if(showPreparationProgress)status("模型已就绪 · 点击播放开始朗读");
  }catch(error){
    preparationError=signal.aborted?"模型准备已取消，可点击重试。":"模型准备失败："+error.message;
    $("model-state").textContent=preparationError;
    neural.disposeWorker();
  }finally{
    preparation=null;updateModelControls();await refreshModel();
  }
}
$("cancel-preparation").onclick=()=>{
  if(!preparation)return;
  preparation.abort();neural.disposeWorker();
  $("cancel-preparation").disabled=true;$("model-state").textContent="正在取消模型准备…";
};
$("download-model").onclick=prepareModel;
$("import-model").onclick=()=>$("model-input").click();
$("model-input").onchange=async e=>{const files=[...e.target.files];e.target.value="";if(!files.length)return;let imported=false;await task("正在校验模型…",async signal=>{
  for(const file of files){signal.throwIfAborted();$("model-state").textContent="校验 "+file.name;await saveAsset(file.name,file,signal);}
  signal.throwIfAborted();neural.disposeWorker();preparationError="";imported=true;status("已导入通过 SHA-256 校验的模型");toast("模型导入完成");
});if(imported&&modelReady)void prepareModel();};
$("clear-model").onclick=()=>{if(!busy&&confirm("删除浏览器中的 NeuTTS 权重和音频缓存？原始图书不受影响。"))task("正在清理模型…",async()=>{neural.disposeWorker();await removeModels();preparationError="";modelReady=false;neural.clearReadyAudio();await clear("audio");$("inference-status").textContent="未实测";$("benchmark-result").textContent="已清除模型，请重新安装并测试";await remove("settings","benchmark");status("模型缓存已清除");});};
function showBenchmark(report){
  const label=report.backend==="webgpu"?"WebGPU（实验）":"WASM · "+(report.threads??1)+" 线程";
  $("inference-status").textContent=label+" 实测完成";
  const box=$("benchmark-result");box.replaceChildren(make("p","", label+" · 初始化："+(report.initMs/1000).toFixed(2)+" 秒"));
  for(const item of report.results){
    const row=make("div","benchmark-row");
    row.append(make("strong","",item.language.toUpperCase()+" · "+item.voice),make("span","", "首块 "+item.firstMs.toFixed(0)+" ms · RTF "+item.rtf.toFixed(3)),make("span","", "合成 "+(item.totalMs/1000).toFixed(2)+" s / 音频 "+item.seconds.toFixed(2)+" s · 对齐 "+item.alignedRanges+" 处"));
    box.append(row);
  }
  box.append(make("small","", "RTF < 1 代表合成快于实时；首块为模型返回 PCM，不是扬声器首声。测试："+new Date(report.at).toLocaleString()));
}
$("benchmark").onclick=()=>task("正在运行 NeuTTS 基准测试…",async signal=>{
  $("inference-status").textContent="正在测试";
  $("benchmark-result").textContent="真实合成三段中英文，绕过音频缓存…";
  try{const report=await neural.benchmark($("device").value,status);signal.throwIfAborted();showBenchmark(report);await safe(put("settings","benchmark",report));status("NeuTTS 推理基准测试完成");}
  catch(e){$("inference-status").textContent="测试未完成";$("benchmark-result").textContent=signal.aborted?"已取消":e.message;throw e;}
});
function downloadFile(blob,name){const url=URL.createObjectURL(blob);const link=document.createElement("a");link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),30000);}
$("export-chapter").onclick=()=>{if(!book)return;const target=book.chapters[chapter],name=book.title+" - "+target.title;task("准备导出章节音频…",async signal=>{
  const chunks=[];let size=0,i=0,previous=null;const config=settings(),profile=currentPauseProfile();
  const readable=target.items.filter(item=>isSpeakableText(item.text));if(!readable.length)throw Error("本章只有符号，没有可朗读文字");
  for(const item of readable){signal.throwIfAborted();status("正在合成章节 "+(++i)+" / "+readable.length+" 段");const data=await neural.synthesize(item.text,config);signal.throwIfAborted();
    const gap=silence16(readingPause(previous,item,profile).ms);size+=gap.byteLength+data.pcm.length*2;if(size>MAX_WAV_BYTES)throw Error("章节音频超出 128 MiB 导出上限");if(gap.byteLength)chunks.push(gap);chunks.push(pcm16(data.pcm));previous=item;}
  downloadFile(wavBlob(chunks),name.replace(/[\\/:*?"<>|]/g,"_")+".wav");status("章节 WAV 已导出");
});};
$("backup-progress").onclick=async()=>{if(!book)return;await safe(put("progress",book.id,{index,bookmarks:bookmarkList}));downloadFile(new Blob([JSON.stringify({schema:"neureader-progress-v1",bookId:book.id,title:book.title,index,bookmarks:bookmarkList},null,2)],{type:"application/json"}),"neureader-progress.json");};
$("restore-progress").onclick=()=>{$("restore-input").click();};
$("restore-input").onchange=async e=>{const file=e.target.files[0];e.target.value="";if(!file||!book)return;const targetId=book.id;try{
  if(file.size>1e6)throw Error("备份文件过大");const data=JSON.parse(await file.text());
  if(book.id!==targetId||busy)throw Error("当前图书已切换，请重新操作");
  if(data.schema!=="neureader-progress-v1"||data.bookId!==book.id||!Number.isInteger(data.index)||data.index<0||data.index>=book.all.length||!Array.isArray(data.bookmarks))throw Error("备份不属于当前图书或格式无效");
  if(!confirm("用备份替换当前图书的阅读位置及书签？"))return;
  stop("恢复阅读记录");bookmarkList=data.bookmarks.filter(b=>Number.isInteger(b?.index)&&b.index>=0&&b.index<book.all.length).map(b=>({index:b.index,text:book.all[b.index].text.slice(0,45),at:Number.isFinite(b.at)?b.at:Date.now()}));jump(data.index);renderBookmarks();savePosition();toast("已恢复本书记录");
}catch(e){toast(e.message);}};
function showExcerpts(items){
  const box=$("assistant-result");box.replaceChildren();
  if(!items.length){box.append(make("p","hint","未找到相关原文"));return;}
  for(const item of items){
    const button=make("button","excerpt");
    button.append(make("small","",book.chapters[item.chapter].title),make("span","",item.text));
    button.onclick=()=>{if(busy)return;closeSettings();stop("已定位原文");jump(item.global);};
    box.append(button);
  }
}
$("find-text").onclick=()=>{if(book)showExcerpts(searchBook(book,$("book-query").value));};
$("book-query").onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();$("find-text").click();}};
$("extract-chapter").onclick=()=>{if(book)showExcerpts(extractChapter(book.chapters[chapter]));};
let installPrompt;
window.addEventListener("beforeinstallprompt",e=>{e.preventDefault();installPrompt=e;$("install-app").hidden=false;});
$("install-app").onclick=async()=>{if(installPrompt){await installPrompt.prompt();installPrompt=null;$("install-app").hidden=true;}};
window.addEventListener("appinstalled",()=>{$("install-app").hidden=true;$("pwa-status").textContent="应用已安装";});
if("serviceWorker" in navigator){
  // Only production build includes a generated app-shell manifest.
  fetch("./sw.js",{cache:"no-store"}).then(r=>{if(!r.ok)throw Error();return navigator.serviceWorker.register("./sw.js");})
    .then(registration=>{const ready=()=>{$("pwa-status").textContent="新版已就绪 · 关闭此站全部标签页后重新打开";if(phase==="idle"&&!busy)toast("新版已就绪，关闭此站全部标签页后重新打开（模型与图书保留）");};
      if(registration.waiting&&navigator.serviceWorker.controller)ready();
      registration.addEventListener("updatefound",()=>{const worker=registration.installing;worker?.addEventListener("statechange",()=>{if(worker.state==="installed"&&navigator.serviceWorker.controller)ready();});});
      if(!registration.waiting)$("pwa-status").textContent="PWA 已注册 · Android/电脑可安装，iOS 使用 Safari 添加到主屏幕";
    })
    .catch(()=>{$("pwa-status").textContent="开发模式 · 构建并预览后可验证 PWA 安装";});
}else $("pwa-status").textContent="当前浏览器不支持 Service Worker";
// Optional diagnostics run in the background, not in the startup chain.
updateEngineDescription();void refreshCapabilities();void refreshModel();void prepareModel();
void boundedCheck(()=>get("settings","benchmark"),8000).then(({value:lastBench})=>{if(lastBench?.results?.length&&$("inference-status").textContent==="未实测"){showBenchmark(lastBench);$("inference-status").textContent="历史实测记录";}});
updateVoices();books.set(sample.id,sample);const stored=await safe(all("books"));for(const value of stored||[])books.set(value.id,value);
let lastBook="demo";try{lastBook=localStorage.getItem("neureader-last-book")||"demo";}catch{}
await openBook(books.has(lastBook)?lastBook:"demo");
