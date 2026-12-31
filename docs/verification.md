# 0.2.0 验证记录（2026-12-30）

## 实际通过

- `npm test`：19/19 通过。含中文 Chrome 验收判定与缺失运行组件测试（使用单元测试数据，不是实际浏览器 PCM）、原有电子书解析、模型固定版本与语言/音色选择、对齐、WAV 格式、Worker 请求/取消/基准协议（模拟 Worker，仅用于单元测试）、检索与 PWA 静态一致性测试。
- `npm run build`：成功生成无依赖静态应用、PWA manifest、图标及版本化 Service Worker。当前构建包含 19 个应用静态资源、19 个运行组件与许可资源（包括 WASM、MJS、语言和音色数据，不包含 GGUF 权重）。
- Node.js 语法检查：主线程、Worker、构建脚本和生成 Service Worker。
- 使用本机原有 NeuReader 插件的官方 2.0.1 原生 worker、授权缓存中的同一快照 GGUF，验证两份权重文件大小和 SHA-256，并通过三段真实 CPU 合成进行参考测试。未修改 Obsidian 插件或原有模型目录。

### 原生参考测试（非浏览器）

命令（可在有现成原生安装的设备复跑）：

```sh
NEUTTS_NATIVE_RUNTIME="$HOME/code/JackOBSIDIAN/.obsidian/plugins/neutts-reader/runtime/macos-arm64" \
NEUTTS_NATIVE_MODEL="$HOME/.cache/huggingface/hub/models--neuphonic--neutts-mini-1/snapshots/0d00c58515ae2063ef41a9781a64005a0bab6ed0" \
node scripts/native-reference.mjs
```

官方运行版本 2.0.1，CPU-only 模式，原生进程启动至 ready 约 65.3 ms。一次参考运行：

| 语言/音色 | 首块 PCM | 合成总时间 | 生成音频 | RTF | 可靠文字对齐范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中文 Mei | 48.1 ms | 182.1 ms | 4.36 s | 0.0418 | 21 |
| 中文 Wei | 39.0 ms | 182.7 ms | 4.58 s | 0.0399 | 23 |
| English Amelia | 69.3 ms | 169.5 ms | 3.56 s | 0.0476 | 13 |

测量含本机原生 worker 局部 IPC，非标准化跨设备实验。首块 PCM 到达测试程序的时间不是用户听见声音的时间。测试确认音频和时间戳输出，不代表主观音质已评估。这些结果绝不应填入网页 WASM 或 WebGPU 测试状态。

## Chrome 中文真实合成（2026-12-30 19:08 北京时间）

用户在 Mac 正常终端执行 `npm run chrome:prepare`，完成官方源码、ICU 78.3、Emscripten、WASM 编译和 Chrome 159.0.8154.113 端到端运行。首次中文输入「清晨的阳光照进书房。我们打开一本书，安静地阅读。」、Mei 音色、WASM SIMD 单线程、NeuTTS 2.0.1、固定 GGUF 快照。测试报告状态 pass，Chrome 解码时长与模型返回样本数吻合。已将基线归档到 `docs/benchmarks/chrome-zh-wasm-single-thread-2026-12-30.json`，后续重复测试不会覆盖该基线。

| 指标 | 测量 |
| --- | ---: |
| 冷 Worker 初始化（授权权重已导入） | 184.1 ms |
| 首块 PCM | 3.5308 s |
| 合成总时长 | 13.7324 s |
| 音频时长 | 5.16 s |
| RTF（合成用时/音频时长） | 2.6613 |
| 样本数 | 123,840 |
| PCM 采样率 | 24,000 Hz |
| 官方时间戳数 / 可靠对齐范围 | 21 / 21 |
| RMS / 峰值（浮点 PCM） | 0.124408 / 0.684425 |
| WAV（16-bit 单声道） | 247,724 bytes |

实际文件复核：运行组件 identity 为 `d11a4517e445640c40150db01224a806cb37043198b493ba12c6ba7ebf9a03f8`；WAV SHA-256 为 `e8eb9cdc43bbea396c75d12603d5ffc90e8e731ced49e5c1900bd6511e78c1a1`。本机 PCM 文件头、样本数、时长及幅值有效；RMS 约 0.124406、峰值约 0.684418（16-bit WAV 量化后）。未做人工听测。文件在 `build/chrome-smoke/neutts-chrome-zh.wav`，不随源码仓库分发。运行组件在 `public/neutts-runtime/`，生产构建 `dist/` 已包含运行组件。

测试仅对应一次真实短句，未包含下载模型到浏览器前的时间，也未含播放启动时间。第一块 PCM 回调不等于首声播放；当前整段合成后播放，整段等待约 13.7 秒。RTF 2.66 表示生成 1 秒音频需约 2.66 秒计算。吞吐至少需提高 2.66 倍才达到实时，不以加载快代替生成快。原生测试样本、平台路径与测量条件不完全一致，不将其比率作为严格性能对比。

## 阻塞与未验证

- 初期受限执行环境下载解析失败且监听 localhost EPERM；用户正常终端已成功完成首次端到端验收。当前记录基于真实用户终端生成且已独立复核的本地文件，不代表受限执行环境也成功启动 Chrome。
- Chrome 权重手动导入、校验、缓存写入、初始化、中文短句与 WAV 解码已验证；网络下载、第二次访问缓存命中、超额存储、PWA 安装和离线、实际长书与连续朗读仍需实测。
- 中文主观音质、长句、多音字及其他音色、英文、移动端、WebGPU、内存、电量与许可分发仍待验收。
- 自动跨设备同步和生成式问答未开发；章节 WAV 导出与文件处理需要长书测试。

下一阶段：保持单线程通过的运行组件与基线不变，先进行多线程 WASM SIMD 和多轮固定样本性能对比，再评估 WebGPU；目标 RTF 小于 1，并为连续预加载留余量。

## P0 增量验证

- 本轮 24/24 单元测试通过（包含线程模式、流式 Web Audio 时钟调度、取消、数据完整性、Q8 CPU 参考和中文用例；模拟调度不是浏览器推理测试）。
- 真实多线程 WASM SIMD 编译成功，原单线程 runtime identity 保留；两套组件与 WASM 均通过指纹和格式校验。
- 实测本机 HTTP 静态服务器正常返回两套组件与 COOP/COEP 隔离头，拒绝模型文件直接访问。
- 当前环境尝试启动 Chrome 多线程真实性能验收失败于 Chrome 进程 SIGABRT；尚无多线程 RTF。正常终端复测 `npm run chrome:compare`；流式分块验收 `npm run chrome:stream`，中文音质 `npm run chrome:quality`。详见 [P0 开发与验收](p0-performance.md)。

## 2026-12-30 20:23 真实多线程验收与连续阅读增量

- 真实 Chrome 1/2/4 线程各 2 次，均通过；中位 RTF 2.51296 / 1.32254 / 0.72445，首块 PCM 3426.175 / 1840.8225 / 1015.6175 ms。六份 WAV 实际文件均通过 SHA-256 复核，哈希完全一致（且样本数和 21 个可靠对齐一致）。完整归档：`docs/benchmarks/chrome-zh-wasm-threads-2026-12-30.json`。
- 4 线程相对同轮 1 线程吞吐提升 3.47 倍、首块延迟降低 70.36%；该设备短中文样本 RTF 小于 1，非长书或不同音色的保证。
- 新增默认线程启发式、保留手动偏好、两段有界预取和共享 PCM、缓存命中免初始化；新增 `chrome:reader` 连续阅读/缓存重载真实验收。当前受限环境执行尝试仍停在 Chrome SIGABRT（`build/chrome-reader/wasm-mt4/agent-p0/report.json`），需正常终端实测。
- 28/28 单元测试通过，生产静态构建成功（24 个应用 shell 资源，38 个运行组件/许可资源）。流式实际扬声器体验、中文人工音质、持续阅读、离线 PWA、GPU 模型及移动端待验收。

## 2026-12-30 20:40 连续朗读验收、独立符号修复及 WebGPU 真实权重验证

- 用户正常终端四段真实 Chrome 连续朗读与重载缓存通过。原始报告归档 `docs/benchmarks/chrome-reader-2026-12-30.json`；4 次真实合成，最大段间排程间隙 117.33 ms、内部缓冲 0 次，暂停时钟 delta 0 s，刷新后音频缓存 4/4 命中、无 Worker 启动、18.23 ms；尚未人工听测。
- 分句独立标点问题已在阅读队列、选区、预取、缓存入口、合成 Worker 和章节导出中处理，保持原书文本与索引。零 PCM 流式结果立即报错；不伪造音频。新增系统验收插入 6 个独立符号，预期只合成 4 段实际文字。
- `npm test`：33/33 通过，新增 Unicode 可朗读判定、跨章跳过、索引保留、预取与两种播放方式、空 PCM、GGUF v3/Q8_0 解析与数值一致性测试。单元测试非真实浏览器推理。
- `npm run model:inspect`：两份授权权重 SHA-256 核验通过，对五个代表性真实 Q8_0 权重矩阵完成 CPU matvec 参考；归档 `docs/benchmarks/webgpu-gguf-cpu-reference-2026-12-30.json`。不是完整模型推理，也不是 GPU 计时。
- `npm run chrome:webgpu`：受限环境 Chrome 进程退出 SIGABRT，WGSL 尚未执行。正常终端复测，必要时 `NEUTTS_GPU_HEADED=1 npm run chrome:webgpu`。完整说明见 [WebGPU 验证](webgpu-validation.md)。正式语音合成仍仅 NeuTTS WASM。

## 2026-12-30 20:52 WebGPU 真实算子及完整主干前向开发

- 用户 Chrome 正常终端真实五个权重算子验收通过；非 fallback Apple Metal 3，最大绝对误差 2.3842e-7、最大相对 L2 1.28905e-7，派发中位数 0.245–0.595 ms。原始报告归档 `docs/benchmarks/chrome-webgpu-q8-2026-12-30.json`。
- 新增完整主干全序列前向实验：实际模型 9 个物理 block、12 次应用，8 个受控 token 嵌入、所有真实主干 Transformer 权重、循环门控及 Z 投影。CPU 参考 12 层、最终投影有限；4-token 与 8-token 前缀逐点一致。归档 `docs/benchmarks/webgpu-backbone-cpu-reference-2026-12-30.json`。
- WGSL 实验完成代码接入，GPU 权重驻留、层之间无中间读回，集中逐层验证及基准测试；新命令 `npm run chrome:backbone` 独立输出。受限 Chrome SIGABRT（`build/chrome-webgpu-backbone/agent-backbone/report.json`）；真实 GPU 主干验收待用户正常终端，未产生完整语音。
- 39/39 单元测试通过，生产静态构建 27 shell assets、38 runtime assets。保留原始 WASM 二进制与缓存身份。详情见 [WebGPU 验证](webgpu-validation.md)。

## 2026-12-30 21:04 真实 GPU 主干前向及增量 KV/声学 head 开发

- 用户正常终端完整主干 GPU 前向通过：12 次层应用、8-token 真实嵌入，非 fallback Apple Metal 3，GPU 中位前向 4.845 ms，含集中诊断读回 4.990 ms；Z 投影相对 L2 4.69731e-7。归档 `docs/benchmarks/chrome-webgpu-backbone-2026-12-30.json`。
- 新增 12 组 F16 KV Cache（64 token、1.50 MiB），4-token prefill、单步增量、实际 embedding/BOS、96 维声学帧输入与 111 维事件 logits。两条 12-token 独立 CPU 参考前缀逐层最大误差 0；权重 SHA 校验成功。归档 `docs/benchmarks/webgpu-incremental-cpu-reference-2026-12-30.json`。
- 实现实际 4 层 × 4 Euler 步 Flow Head 数学参考和 GPU 计算图。真实 CPU 权重闭环成功生成并反馈 3 个 96 维声学潜变量，下一 Z 和 logits 有限。归档 `docs/benchmarks/webgpu-flow-cpu-reference-2026-12-30.json`。GPU 验收将使用实际 GPU Z/latent，阶段边界诊断读回；不含自由事件采样、voice guidance、中文输入或 PCM。
- 两个新真实 Chrome 验收命令 `npm run chrome:incremental` 与 `npm run chrome:flow` 在受限终端均停于 Chrome 启动 SIGABRT。需要正常终端复测，不能宣称新 GPU 图已通过；正式朗读仍使用原 NeuTTS WASM。47/47 单元测试通过，生产静态构建 32 shell assets、38 runtime assets。


### 增量与 Flow 真实 Chrome 通过；PCM 解码阶段

- 用户正常终端成功完成 `chrome:incremental`（prefill 3.345 ms / 单步 2.9725 ms）和 `chrome:flow`（3 帧、Flow 3.325 ms），原始报告已归档在 `docs/benchmarks/chrome-webgpu-incremental-2026-12-30.json` 与 `docs/benchmarks/chrome-webgpu-flow-2026-12-30.json`。
- `npm run model:decoder` 通过真实权重解码 CPU 参考，3 个实际 CPU Flow latent、5760 个 24kHz PCM 样本、0.24 秒；前 2 帧的 PCM 在完整 3 帧中逐样本一致。原始报告 `docs/benchmarks/webgpu-decoder-cpu-reference-2026-12-30.json`。
- 解码 GPU graph、独立验证与 WAV 导出已实现。正常终端运行 `npm run chrome:decoder`；受限终端 Chrome 初始化 SIGABRT（独立 agent-decoder 目录），未运行 GPU 图，不宣称通过。输出是受控潜变量的非语言波形，不是中文语音。
- 53/53 单元测试通过，`npm run build` 通过（34 shell assets、38 runtime assets）。正式阅读器 WASM 运行时未改。

### PCM 真实通过；官方中文/音色条件

- 用户正常终端 `chrome:decoder` pass，Apple Metal 3 非 fallback；5760 个 PCM 样本、Chrome 解码 0.24 秒、12 检查点通过，PCM relative L2=2.27006e-5、解码中位 7.045 ms。原始报告归档 `docs/benchmarks/chrome-webgpu-decoder-2026-12-30.json`，WAV SHA-256 复核一致。受控波形不是语言音频。
- 独立官方前处理 WASM 已实际编译并发布到 `public/neutts-frontend`，未覆盖生产 WASM。`npm run model:prompt` 用真实官方前处理执行 Mei/Wei/Hao，主样本官方中文 token + 44 个声学帧 + 参考事件共 190 个 prefill 元素，双分支 CFG 及 101 项参考 gap 概率 CPU 参考通过。归档 `docs/benchmarks/webgpu-prompt-cpu-reference-2026-12-30.json`。
- 新增 `npm run chrome:prompt`，在受限终端启动 Chrome SIGABRT，需正常终端实测 actual GPU prefix；未自由采样或合成中文音频。57/57 单元测试与生产静态构建通过（37 shell assets、57 runtime assets）。
