# NeuReader Web 0.2.0 · NeuTTS-only

独立的本地有声阅读器。此次改版仅使用官方 **NeuTTS Mini 1** 作为朗读模型，不采用任何替代 TTS 模型、Web Speech 系统语音或云端朗读 API。图书解析、书架、书签、音频播放与模型权重缓存都在用户浏览器中完成。

**2026-12-30：Chrome 中文 WASM 真实合成首个里程碑通过。** 使用官方 NeuTTS 2.0.1 源码、固定 GGUF 权重和官方 Mei 音色，在 Chrome Worker 实际生成并解码了 5.16 秒的中文音频。运行组件已成功构建；当前单线程首次实测 RTF 2.6613；后续 1/2/4 线程六次对比均通过，4 线程中位 RTF 0.72445，单短句已达实时。四段真实连续朗读与刷新后缓存验收已通过；本轮修复独立符号卡顿，新增回归验收。主观音质与真实长书体验待验收。WebGPU 已通过真实权重、主干、KV、Flow、PCM 与官方中文/音色前缀验收；真实 Chrome 硬件 GPU 中文端到端生成已通过（1.76 秒音频、计算 RTF 0.986）。已新增可手动选择的 WebGPU 正式阅读器实验后端，连续朗读/缓存及同输入性能对比已通过：WebGPU 中位 RTF 0.543，四线程 WASM 0.728（同输入、音频时长不同）。未部署运行组件时，页面会明确提示，不会回退到其他语音。

## 首个里程碑：Chrome 中文音频（已通过）

本机 Chrome 159.0.8154.113，单线程 WASM SIMD，中文 Mei，输入「清晨的阳光照进书房。我们打开一本书，安静地阅读。」：初始化 184.1 ms、首块 PCM 3.531 s、合成 13.732 s、音频 5.16 s、RTF 2.6613、21 个文字对齐范围。完整 [实测基线](docs/benchmarks/chrome-zh-wasm-single-thread-2026-12-30.json) 已保存；原始 WAV 保留在本机 build/chrome-smoke/，SHA-256 已复核。首次音频生成成功不等于实时朗读，下一阶段优先将 RTF 降至 1 以下。

在正常本机终端运行（首次需联网，已安装的官方 Obsidian 插件、授权模型缓存与 Chrome 可以复用）：

```sh
cd ~/code/NeuReader-Web
npm run chrome:prepare
```

脚本准备固定版本官方源码、Emscripten 和 ICU 中文前处理资源，编译 WASM SIMD，然后以临时 Chrome 配置直接运行真实推理。验收成功后输出 `build/chrome-smoke/report.json`（初始化耗时、首块 PCM、RTF 等）和 `build/chrome-smoke/neutts-chrome-zh.wav`（浏览器实际生成并解码验证的中文音频）。失败不会生成假音频。构建后可单独复跑 `npm run chrome:smoke`，也可启动 `npm run dev` 打开 http://localhost:4173/chrome-smoke.html 手动导入、合成、试听、导出。没有服务器推理，也没有替代模型。详见 [Chrome 验收说明](docs/chrome-milestone.md)。

## 当前 P0：多线程与实时性能

在已保留的 Chrome 单线程实测基线上，已实际编译独立 pthread 运行组件，并接入 1/2/4 线程选择、可选流式播放、中文听测用例、WebGPU 算子数值探针。用户正常终端完成六次真实 Chrome 对比，四线程吞吐提升 3.47 倍，六个 WAV 哈希一致。未进行真正的 WebGPU 模型推理。详见 [性能优化与验收](docs/p0-performance.md)。使用 `npm run chrome:compare` 复测 1/2/4 线程；`npm run chrome:reader` 验收四线程四段真实连续朗读、暂停恢复、重载后缓存命中。独立标点、装饰符号及 emoji 保留显示和原有书签索引，但不进入朗读、预取及章节导出队列。新增 `npm run chrome:webgpu` 使用实际 NeuTTS Q8_0 权重验证五个矩阵算子；五个真实权重算子已在 Chrome Apple Metal 3 非 fallback 适配器上通过。新增 `npm run chrome:backbone` 进行 9 个物理层、12 次层计算的 GPU 驻留前向测试，真实 Chrome 主干 GPU 前向已通过，8-token 中位 4.845 ms；新增 `npm run chrome:incremental`（F16 KV 与事件头）及 `npm run chrome:flow`（受控声学潜变量生成反馈），真实 Chrome 增量 KV 与 Flow Head 实测均已通过（单步中位 2.9725 ms、Flow Head 中位 3.325 ms）。新增 `npm run chrome:decoder`，验证实际 GPU 声学帧到 24 kHz PCM（非语言波形）：独立 CPU 参考及真实 Chrome GPU 解码均已通过（0.24 秒波形、7.045 ms、仅解码 RTF 0.02935）。新增独立官方中文前处理 WASM 组件及 `npm run chrome:prompt`，实际 190-token 中文/音色前缀、CFG 与参考间隔分布的真实 Chrome GPU 验收已通过（prefill 168.625 ms）。新增 `npm run chrome:speech`，真实中文自由事件、双分支 CFG、GPU Flow 及音色预热 PCM 解码实验；`npm run model:speech` CPU 实际权重参考成功，生成 1.76 秒中文音频。真实 Chrome 端到端已通过，计算 RTF 0.986、冷启动 RTF 1.751。新增正式 WebGPU Worker 复用 KV 和 Flow、片段 PCM/逐字高亮、独立缓存、GPU 解码资源复用；实际权重 CPU 合并事件参考与原始 WAV 一致。运行 `npm run chrome:gpu-reader` 验收连续朗读、暂停和刷新缓存，`npm run chrome:gpu-compare` 对比同一输入 WASM 四线程与 WebGPU，`npm run chrome:gpu-smoke` 测试真实 Worker 分块 PCM。正式 GPU Worker 已通过正常 Chrome 四段连续朗读、独立符号跳过、刷新缓存和两轮性能对比；新增自然停顿设置及对应回归验收，尚待正常 Chrome 复测。详见 [WebGPU 验证](docs/webgpu-validation.md)。设备满足跨域隔离且逻辑 CPU 数至少 8 时，默认优先选择 4 线程（已保存的手动选择优先）；真实性能因设备而异。`npm run chrome:quality` 生成四类中文样本；`npm run chrome:stream` 验证分块 PCM 与最终音频一致。

## 启动

Node.js 20+，不需要安装 npm 依赖：

```sh
npm run dev
```

打开 http://localhost:4173。首次可使用内置原创中英文示例，或导入 EPUB、MOBI、TXT、Markdown。

生产构建与 PWA 预览：

```sh
npm test
npm run build
npm run preview
```

将 `dist/` 部署到 HTTPS 静态站点。浏览器不需要 Node、Python、模型 API Key 或单独的推理服务。开发预览不注册 Service Worker；生产预览才可进行 PWA 安装和离线测试。使用 Chrome/Edge（电脑或 Android）安装，iOS Safari 使用分享菜单添加到主屏幕。安装入口依浏览器而异。

## 模型管理

1. 确认已阅读 [官方模型许可](https://huggingface.co/neuphonic/neutts-mini-1)。
2. 在「模型管理」中下载固定版本的两个 GGUF（约 78.5 MB）；如果浏览器因为授权/CORS 无法直接访问，下载后手动导入。
3. 两份模型都使用文件大小、GGUF 文件头与 SHA-256 校验，写入独立 IndexedDB 版本缓存。用户可取消下载、分开导入两个文件、清除缓存。缓存不保证永久保留，受浏览器剩余存储与清理策略影响。
4. 构建并部署 WASM 组件后，点击「初始化模型」，再运行真实推理测试。**只有测试返回真实 PCM，才能认定端侧推理成功。**

模型固定版本和校验值与原有 NeuReader Obsidian 插件一致。现有授权下载的 HF 缓存可作为手动导入来源：

```text
~/.cache/huggingface/hub/models--neuphonic--neutts-mini-1/snapshots/0d00c58515ae2063ef41a9781a64005a0bab6ed0/
  neutts-backbone-q8_0.gguf
  neutts-decoder-q8_0.gguf
```

浏览器不读取任意本机目录，不保存访问令牌，不绕过模型授权。权重和本地运行组件不得提交到源码仓库；公开部署前需按 NeuTTS Open License 1.1 和第三方许可处理运行组件与内置声音的分发。

## 开发进度

| 优先级 | 功能 | 当前状态 |
| --- | --- | --- |
| P0 | WASM / WebGPU 实际推理性能 | Chrome 1/2/4 线程两轮真实验收通过，中位 RTF 2.513 / 1.323 / 0.724；单短句实时；真实 Q8_0 GPU 算子 5/5 通过；完整主干真实 GPU 前向通过（8-token 中位 4.845 ms）；增量 KV、Flow Head 真实 GPU 验收通过；PCM 解码器真实 GPU 验收通过（仅解码 RTF 0.02935）；官方中文/音色前缀 GPU 验收通过；完整中文 GPU TTS 真实 Chrome 端到端验收通过（RTF 0.986）；正式 GPU Worker 连续/缓存/同输入性能对比通过（GPU 0.543 / WASM mt4 0.728），自然停顿新版待实测 |
| P0 | 中文高质量端侧语音 | Chrome 使用官方 Mei 生成有效 24 kHz PCM 与 21 个时间戳；Mei / Wei / Hao 四类中文音质回归用例已接入，主观音质待验证 |
| P0 | 模型下载、初始化、缓存 | 真实 Chrome 手动导入两份权重、校验、缓存写入及初始化已通过；页面刷新后四段音频缓存命中且不创建 Worker；网络下载和缓存压力待验收 |
| P1 | NeuTTS Mini 1 浏览器移植 | C ABI → Emscripten C++ 桥接 → Web Worker；ICU 交叉编译与 Chrome 中文真实合成已通过；其他声音、语言及浏览器兼容性待验证 |
| P1 | PWA | Manifest、图标、生成式 Service Worker、本地离线壳、安装入口已实现，尚未在真实浏览器验收 |
| P1 | 精确高亮、连续预加载 | 真实词级时间戳驱动；纯汉字 + 单音节映射、英文逐词匹配；无法可靠对齐时只高亮段落。两段有界预取、共享进行中的 PCM 分块、缓存命中免模型初始化、可选流式调度已接入，真实四段连续朗读已通过（内部缓冲 0 次）；独立符号回归已通过；新增自然停顿及暂停中断测试，新版真实 Chrome 回归待实测 |
| P2 | 有声书导出、跨设备同步 | 当前章 WAV（原始 24 kHz 单声道）、本书位置与书签 JSON 手动迁移已实现；整书批量导出与自动同步待开发 |
| P2 | AI 阅读助手 | 已加入离线原文检索、提取式章节要点；无额外语言模型，非生成式书籍对话 |

完整移植和验收说明：[docs/wasm-port.md](docs/wasm-port.md)。开发实测记录：[docs/verification.md](docs/verification.md)。

## 架构

```text
本地图书 → 安全文本解析 → IndexedDB 书架 / 书签
                         ↓
                 分段 / 朗读队列
                         ↓
              NeuTTS 专用 Web Worker
                         ↓
      GGUF 权重缓存 + Emscripten WASM（中文已验收）
                         ↓
        24 kHz PCM + 官方时间戳 → Web Audio
                         ↓
         时间戳高亮 / 下一段预加载 / WAV
```

模型和音频缓存独立，缓存键绑定模型快照、运行组件身份、音色、语言和文本。语速在 Web Audio 播放阶段调整，避免重复合成。音频缓存软上限 100 MiB。旧版本产生的音频缓存会随数据库升级清除，图书与书签保留。模型只在 Worker 中初始化；取消正在进行的推理会终止 Worker 以避免过时音频。默认整段合成后播放 + 下一段预取，可选择实验性分块流式播放（四段真实调度与暂停验收已通过；实际扬声器及长书待验收）。

阅读位置、全书估算进度、睡眠定时、选区朗读、主题、书签等保留。纯文本 EPUB、无 DRM 的传统 MOBI（未压缩或 PalmDOC）、UTF-8/部分 GB18030 TXT、简单 Markdown 支持不变；固定版式、漫画、扫描书、KF8/AZW3、复杂排版暂未支持。图书内容不作为活跃 HTML 插入；拒绝 DRM。

## 源码

- `src/model.js`：官方下载清单、SHA-256、模型缓存、音色选择。
- `src/ai-worker.js`：WASM 加载、NeuTTS 推理、时间戳及性能采样。
- `wasm/bridge.cpp` / `wasm/CMakeLists.txt`：官方 C ABI 的实验性 WASM 桥接。
- `scripts/wasm-probe.mjs` / `scripts/wasm-build.mjs`：编译依赖检查及构建。
- `scripts/chrome-prepare.sh` / `scripts/icu-prepare.mjs`：固定版本工具链与 ICU 中文资源准备。
- `chrome-smoke.html` / `scripts/chrome-smoke.mjs`：真实 Chrome 合成、数据与 WAV 验收。
- `src/engines.js`：Worker 请求、缓存、预加载和 Web Audio 控制。
- `src/timing.js` / `src/wav.js` / `src/assistant.js`：对齐、导出、本地检索。
- `scripts/build.mjs`：无依赖静态构建 + 版本化离线缓存。
- `scripts/native-reference.mjs`：使用已有授权原生组件的独立参考测试，**不作为网页运行时**。
- `src/ebook.js` / `src/reading.js` / `src/storage.js` / `src/app.js`：现有阅读器功能。

参考官方资料：[NeuTTS Mini 1 模型卡](https://huggingface.co/neuphonic/neutts-mini-1)、[NeuTTS 运行时](https://github.com/neuphonic/neutts)。

### 自然朗读停顿

朗读设置新增「朗读停顿」，默认「自然」：同段分句 220 ms、句间 380 ms、自然段间 850 ms、标题前后 1050 ms、章节间 1500 ms；技术长度切分仅 120 ms。紧凑为 0.6 倍、舒缓为 1.5 倍、无额外停顿为 0。设置在本地保留，停顿基于音频时钟，暂停会冻结，停止/切换会立即取消；独立符号不额外插入静音，段内 GPU 声学分片保持原调度。原始 PCM、音色、模型和缓存键均不变，预取继续进行；导出章节 WAV 同样包含所选停顿。

### 极简阅读界面（桌面及手机）

首页仅展示书架／目录／书签、正文、导入图书、设置和底部播放控制；停止与朗读选区等动作按当前状态出现。左侧导航可折叠，手机上默认为抽屉式导航。原右侧常驻面板已移入「设置」对话框：

- 朗读：音色、语言、语速、自然停顿、正文跟随、睡眠定时。
- 外观：字号、深色主题，保存在当前浏览器。
- 图书：章节 WAV 导出、进度备份／恢复、书内搜索和提取要点。
- NeuTTS：推理后端、模型权重下载／导入、初始化和缓存。
- 高级：流式播放、设备能力、真实性能测试、音频缓存管理、PWA 安装。

当模型或运行组件未配置时，首页才显示配置入口；点击播放也会引导至 NeuTTS 设置。所有现有模型、GPU/WASM 推理、语音缓存和图书存储逻辑保持原有身份与格式，不需要重新下载模型。既有浏览器数据使用原 URL/端口访问即可继续使用。

2026-12-30：80/80 自动化测试及静态 PWA 构建通过；在 Chrome 独立开发端口检查了桌面 1512px 以及手机 390×844px 的显示、目录跳转、书签、设置分类、深色模式、缺失模型的播放引导和模型许可提示，未出现控制台错误。独立端口未导入模型，本次浏览器验证针对 UI，不替代实际 TTS 性能与听感验收。

## 公开发布与许可

自有代码采用 [MIT](LICENSE)，**不包含对 NeuTTS 模型及其派生运行组件的再许可**。完整 [许可与署名](public/licenses/NOTICE.md)、[NeuTTS Open License 1.1](public/licenses/neutts/LICENSE) 及第三方许可随站点提供。商业使用应遵守 NeuTTS 许可第 5 节的收入门槛等条件。

生产部署采用 Cloudflare Pages（`reader.jackyra.com`，备用 `neureader-web.pages.dev`）和 R2（`models.jackyra.com`）。仅模型下载经网络，电子书、本地音频合成和模型缓存仍在用户设备上运行。参阅 [部署指南](docs/cloudflare.md)。

### 移动端朗读兼容与缓冲

- iPhone/iPad：保留 NeuTTS 端侧推理，把校验后的 24 kHz PCM 编码成短 WAV，通过同一个原生 HTML 音频元素播放；用户点击时解锁，支持音频中断后点击继续。支持 Audio Session 的设备声明 playback 类别，旧设备仍可使用媒体元素。iOS 不使用实验性分块 Web Audio 输出。
- Android：首段较短或测得 RTF 较高时，预先准备下一句；播放中在内存保留最近至多 8 段、16 MiB 的真实 PCM，滚动预取 3 句。持久缓存写入不阻塞下一句；若启用实验性流式输出，使用 1.25 秒缓冲，断流时重新积累缓冲。
- 不改变原有自然停顿档位或音色、权重，也不使用系统语音或服务端推理。实际 RTF 高于实时播放能力时仍可能等待；可在设置的高级面板查看实际传回的 RTF、切换可用后端或降低语速。
- 已添加移动播放、暂停恢复、缓冲、取消和内存上限的自动化测试；桌面模拟不能代替 iPhone 17 和 vivo X200 Pro mini 真机的主观听感验收。PWA 更新后须关闭此站所有标签页再重新打开，保留本地模型与图书。


### 移动端设备检测与网页更新（2026.12.31-r2）

高级设置中的音频输出通道在启动时同步显示（iOS 原生媒体、Android Web Audio 移动缓冲）；它不代表扬声器已实测。CPU/运行组件、WebGPU、模型缓存和存储配额分别检测，有明确超时，不再阻塞音频状态或阅读器启动。高级设置可手动重新检测。若旧 PWA 仍在使用旧资源，停止朗读并关闭其它阅读器标签页后访问 `/update.html`，点击更新，仅替换应用 shell，不删除 IndexedDB 中的书籍、进度、模型和音频。
