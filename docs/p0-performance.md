# P0 性能优化 · 2026-12-30

## 已构建的实验运行时

- `public/neutts-runtime/`：原始 Chrome 中文实测通过的单线程 WASM SIMD，identity `d11a4517e445640c40150db01224a806cb37043198b493ba12c6ba7ebf9a03f8`，保持原样。
- `public/neutts-runtime-mt/`：本轮真实编译成功的 pthread + WASM SIMD 运行时，identity `ce0c2a0a064f63473d5c520fee573b401f9538eef510fbde6facf374ab216f78`。通过 WebAssembly.validate 和成品 SHA-256 指纹校验；WASM 导入线性内存，编译时启用共享内存及 pthread。支持向官方 C ABI 传入 2 或 4 的目标线程数；4 线程短中文样本 RTF 已通过实际 Chrome 测试；线程利用率及内存消耗仍须测量。预创建 12 个备用 pthread Worker 供模型不同 GGML 线程池使用，不能当成 12 个模型计算线程。
- 两套运行时不共用构建目录、缓存身份或产物覆盖路径。仍只使用同一官方 NeuTTS 2.0.1 与同一固定模型快照，未换模型或增加其他 TTS 后端。
- 本机静态服务器验收：两套运行时 manifest/WASM 返回 HTTP 200，COOP `same-origin`、COEP `require-corp`；本机 `model/*.gguf` 不通过 HTTP 对外暴露（404）。生产构建包含两套运行组件，不包含权重。

## 真实性能结果（20:23 北京时间）

用户在正常终端运行两轮对比，6/6 通过。完整原始报告归档：[线程基线 JSON](benchmarks/chrome-zh-wasm-threads-2026-12-30.json)。已独立核验两套运行组件 identity、六份 WAV 文件头、样本长度和 SHA-256。

| WASM 线程 | 通过 | 中位 RTF | 首块 PCM 中位数 | 相对 1 线程吞吐 |
| --- | --- | ---: | ---: | ---: |
| 1 | 2/2 | 2.5130 | 3426.2 ms | 1.00× |
| 2 | 2/2 | 1.3225 | 1840.8 ms | 1.90× |
| 4 | 2/2 | 0.72445 | 1015.6 ms | 3.47× |

同一设备、同一原始中文输入、Mei、Chrome 159.0.8154.113、逻辑 CPU 数报告 16；每次新 Chrome profile。六份 WAV 均为 5.16 s / 123840 samples、24 kHz 单声道，21 个可靠对齐范围，SHA-256 完全相同：`e8eb9cdc43bbea396c75d12603d5ffc90e8e731ced49e5c1900bd6511e78c1a1`。四线程比同轮单线程首块延迟降低约 70.36%，5.16 秒音频的中位合成用时约 3.74 秒。说明该短句达到实时吞吐且此样本输出一致；不能据此断言所有中文发音、长文本、手机或四线程在其他设备上的性能。

已保留单线程原始基线 2.6613。正常用户终端实测成功；受限执行环境本身仍会在 Chrome 启动时 SIGABRT，用户正常终端的四段连续阅读验收已通过；新增独立符号场景尚待复跑。

## 在正常 Mac 终端验收

已有产物，无需再次下载工具链或模型：

```sh
cd ~/code/NeuReader-Web
npm run chrome:compare
```

默认顺序运行 1/2/4 线程各两次，每次新 Chrome profile，同样的中文、音色、GGUF、绕过音频缓存；不并行竞争 CPU。结果逐次写入 `build/chrome-perf/<device>/baseline/<run>/report.json` 与 WAV，并输出各设备中位 RTF、首块耗时和通过次数。比较需留意音频生成时长、系统负载及样本数量；只有 pass 结果才计入中位数，不把失败统计成速度。可用 `NEUTTS_PERF_REPS=1 npm run chrome:compare` 快速单轮，或设置为 3–5 多轮。建议测试前停止其他朗读和高负载任务，同一电源/性能设置。

单独重建多线程时：`npm run chrome:threads`；它不会覆盖单线程成品。既有官方模型可从 `model/` 本地目录、授权 HF 缓存或 `NEUTTS_NATIVE_MODEL` 指定目录加载；始终校验 SHA-256。

## 连续播放与音质

- `npm run chrome:quality`：按固定原创中文测试语句生成短句、多音字、数字日期价格、中英混排，使用 Mei/Wei/Hao 官方音色。默认单线程；可在实际比较后运行 `NEUTTS_SMOKE_DEVICE=wasm-mt4 npm run chrome:quality` 等。报告包括 PCM、时间戳和人工听测关注项，不将有效 PCM 自动判定为发音正确。
- `npm run chrome:stream`：测试真实 NeuTTS PCM 回调通过 Worker 分块传输，逐采样与最终 PCM 校验；记录块数与首块到达主线程时间。不自动宣称扬声器播放或无间隙通过。
- `npm run chrome:reader`：正常终端默认四线程，独立浏览器 profile；真实合成并播放 4 个短中文段落，测量首段排程、段间排程间隙、内部缓冲次数、源时钟暂停恢复，刷新页面后检查原权重、4 个音频缓存命中，且无需重新启动模型 Worker。输出 `build/chrome-reader/wasm-mt4/latest/report.json`（原始通过报告已归档；新增独立符号场景在受限环境的 Chrome 启动失败，待正常终端复跑）。该测试测量调度层，不是扬声器声学测量，也不自动要求信息未验证的零间隙。
- 本轮将当前页面的下一段预取扩展至有界两段，先请求较近段落；前台加入未完成的预取时可重放已有真实 PCM 块并继续接收后续块；播放缓存时先按 manifest/模型/文本/音色/线程计算缓存键，命中则免 WASM 内存分配和权重加载。刷新后缓存命中已通过真实验收：四段均命中，无需重新创建 Worker，合计 18.23 ms。
- 正常页面 `npm run dev`，可在「推理后端」选择 1/2/4 线程；支持隔离且逻辑 CPU 数至少 8 时优先选 4 线程，4–7 优先 2 线程，否则单线程，已保存的可用手动选择优先。这是能力启发式，不是每台设备实测结论。勾选「边合成边播放（实验）」试验首声体验。初始缓冲 0.3 秒音频，以 Web Audio 时钟调度，速度不足时允许出现缓冲等待；暂停保持时钟、停止取消已排程 source 和正在推理的 Worker。流式播放的真实扬声器延迟、断续、长书稳定性暂待验证。文字严格高亮使用最终可靠时间戳，最终对齐结果未到达前只保持段落高亮；缓存命中不再次推理。

## WebGPU 技术可行性

基于已下载的官方 NeuTTS v2.0.1 和固定 ggml 提交 `d9fe7bff3d2bf4d077e25c654486d02c321734aa` 的源码检查：ggml 已有 `src/ggml-webgpu` 和 Q8_0 等部分算子支持，Emscripten 路径需要 Emdawnwebgpu，以及 JSPI 或 Asyncify。NeuTTS `runtime/src/runtime/src/backend.cpp` 仍固定查找 CPU device 与 CPU 线程池；`gguf_file.cpp` 默认 CPU 缓冲区，MiniTTS 与 decoder 中还存在直接访问主机 tensor.data 的逻辑。仅设置 `GGML_WEBGPU=ON` 不等于把 NeuTTS 计算图迁移至 GPU。

设备面板升级为「验证 NeuTTS WebGPU 权重算子」，使用实际官方模型的主干 3 个、解码器 2 个 Q8_0 矩阵，检验 GPU 输出与 CPU 参考、上传/派发/读回耗时。已通过本地 GGUF 权重读取及 CPU 参考测试；正常终端运行 `npm run chrome:webgpu`，或者打开阅读器设备面板。用户正常 Chrome 已通过五个实际 GPU 算子（Apple Metal 3 非 fallback，最大绝对误差 2.3842e-7）。完整主干 12 次层计算真实 GPU 前向已通过（8-token 中位 4.845 ms）；增量 F16 KV/事件头与 Flow Head 声学潜变量反馈真实 Chrome 均通过（单步 2.9725 ms、Flow 3.325 ms）；受控声学潜变量到 24 kHz PCM 的 MiniDec/SEANet 真实 Chrome GPU 验收通过（7.045 ms / 0.24 秒，单独解码 RTF 0.02935）；官方中文前处理及实际 190-token 音色前缀 CPU 参考通过，GPU 待 `npm run chrome:prompt` 验收；这不是完整 NeuTTS GPU 推理，不可将算子数据当 RTF。参见 [WebGPU 验证与后续移植](webgpu-validation.md)。

## 连续朗读与独立符号回归（20:30 后）

用户正常终端 `chrome:reader` 验收通过，归档 [四段原始报告](benchmarks/chrome-reader-2026-12-30.json)：4 次真实合成，首段排程 1641.29 ms，最大段间排程间隙 117.33 ms，内部缓冲 0 次，暂停源时钟完全冻结（delta 0 s），刷新后四段全部缓存命中，未创建 Worker，缓存检索总用时 18.23 ms。该报告是修复独立符号之前的真实结果，不能当作符号回归的通过证据。

分句原有文本与索引保持不变；仅含标点、emoji、装饰符号或空白的片段不再进入模型与缓存、预取、播放或章节音频导出，朗读队列跨过它们。文字、数字及与文字相连的标点不丢弃。无 PCM 的异常流式结果立即报错。33 个单元测试通过，新增 Chrome 验收序列在 4 段原创文字之间插入 6 个独立符号，验证非流式和流式跳过及实际合成次数仍为 4；等待正常终端复测。

## 部署与 PWA

开发/生产预览服务器已加 `Cross-Origin-Opener-Policy: same-origin`、`Cross-Origin-Embedder-Policy: require-corp` 和 `Cross-Origin-Resource-Policy: same-origin`。真实 HTTPS 静态站点也必须设置这些响应头，否则仅单线程可用。部署后应确认 `crossOriginIsolated === true`；如果旧 Service Worker 缓存仍返回旧响应，请先更新站点缓存、关闭旧网页再打开。权重导入和已有图书不能因不必要的清站操作而丢失。PWA 安装、完整离线、多线程离线与手机尚待真实浏览器验收。

优先验收顺序：1/2/4 线程中文可用性与固定样本 RTF 已通过 → 四例音质听测及真实流式连续阅读 → WebGPU 实际模型计算图验证 → PWA 与长书测试。目标单样本 RTF < 1 已达到，下一步扩展至多段与不同音色；不能用算子微基准或缓存播放冒充端侧推理性能。
