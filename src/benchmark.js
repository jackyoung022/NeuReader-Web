// Original short validation prompts shared by the browser and optional native reference.
export const BENCHMARK_CASES=[
  {language:"zh",voice:"mei",text:"清晨的阳光照进书房。我们打开一本书，安静地阅读。"},
  {language:"zh",voice:"wei",text:"今天是十二月三十日，上午九点十五分。请阅读这段中文。"},
  {language:"en",voice:"amelia",text:"A quiet morning is a good time to open a book and read."}
];
// Original Chinese human-listening regression corpus. Expected pronunciation
// hints are review criteria, not automatic ASR scores.
export const CHINESE_CASES=Object.freeze([
  {id:"baseline",...BENCHMARK_CASES[0],review:"语义完整、自然停顿、无异常噪声"},
  {id:"polyphone",language:"zh",voice:"mei",text:"银行门口的银杏树长高了，行人沿着长长的街道前行。",review:"银行的行读 háng，行人和前行读 xíng，长高读 zhǎng，长长读 cháng"},
  {id:"numbers",language:"zh",voice:"wei",text:"2026年12月30日，气温是18.5度，书价为39.90元。",review:"日期、小数、价格的读法正确"},
  {id:"mixed",language:"zh",voice:"hao",text:"我打开 Chrome，阅读一本关于 AI 的书，然后记录下思考。",review:"中英文混排读法、句尾完整"}
]);

export const CONTINUOUS_CASES=Object.freeze([
  "雨后的清晨，院子里传来清脆的鸟鸣。我把书放在窗边的小桌上。",
  "读到有趣的地方，我停下来想一想，再把新发现写在笔记本里。",
  "窗外的树叶轻轻摇动，阳光穿过枝条，在地面留下细碎的光影。",
  "当我合上书时，已经读完了一个完整的故事，心里感到十分平静。"
]);
