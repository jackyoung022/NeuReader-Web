# Chrome 中文音频里程碑（2026-12-30 已通过）

## 唯一目标

在 Chrome 的 Web Worker 中通过 WASM SIMD 运行官方 NeuTTS Mini 1，使用原有授权版本权重、官方中文 Mei 音色及中文 G2P，生成可以实际播放的 24 kHz 单声道 PCM。整个合成不依赖原生推理进程、Web Speech、其他 TTS 或云端 API。先验证可行性，再优化速度；此阶段不以 WebGPU 或移动设备为验收条件。

## 执行（正常本机终端）

```sh
cd ~/code/NeuReader-Web
npm run chrome:prepare
```

自动流程准备 NeuTTS v2.0.1（508ae30ef672c0c523365d1671fbbd29851ada4d）、Emscripten 4.0.23（如已有 SDK 则使用现有版本）、ggml 官方固定提交以及 ICU 78.3 精简前处理数据。不修改 Obsidian 插件，不上传图书、音频或模型，也不安装到 Homebrew 或系统目录；SDK 和源码下载到项目 build/vendor。首次可能需要较长时间。已有的官方本机 G2P、音色、许可和 HF 模型快照需要保留。当前 macOS 示例使用项目现有 Obsidian 安装路径；其他设备可以设置 NEUTTS_DATA、NEUTTS_VOICES、NEUTTS_LICENSES、NEUTTS_NATIVE_MODEL。需要本机 icupkg（ICU 78.3）与 Chrome，可使用 ICUPKG 和 CHROME_BIN 指定现有可执行文件。

若仅重跑 Chrome 验收，不必重新编译：

```sh
npm run chrome:smoke
```

构建与验收使用真实模型文件，先校验固定版本大小、SHA-256；浏览器导入时再次验证 GGUF 文件头与内容。自动验收在临时 Chrome 配置中运行页面，通过文件表单导入本机授权文件、绕过音频缓存调用 worker、等候真实合成并解码生成的 WAV。不会登录 Chrome 或改变原有浏览器数据。

## 成功判定

- 真实 NeuTTS 2.0.1 WASM 组件与指纹校验通过，实际执行中文合成；
- 音频为有限、非静音的 24,000 Hz 单声道 PCM，时长合理；
- Chrome 可解码并加载对应 WAV；
- report.json 记录冷初始化、首块 PCM、完整合成时间、音频时长、RTF 与时间戳数量；状态为 pass；
- 生成 build/chrome-smoke/neutts-chrome-zh.wav，可试听。自动校验不代替中文语言、声调和音质的人工听测。

如实际输出失败，保留 report.json 或终端错误，不应把原生基准结果填写为 WASM 结果。RTF 小于 1 是后续性能优化目标，不是首次生成音频的硬性门槛。

## 手动验收

构建成功后运行：

```sh
npm run dev
```

Chrome 打开 http://localhost:4173/chrome-smoke.html；选择同一快照的两个官方 GGUF，输入中文，点击合成。试听并下载 WAV；再测试主阅读器中的中文书籍朗读、暂停恢复和连续段落。

## 实测结果与下一阶段

2026-12-30 19:08:49（北京时间），正常 Mac 终端运行完整流程成功，Chrome 159.0.8154.113 的独立测试环境通过真实中文合成及 WAV 解码。已复核运行组件指纹、WAV SHA-256、PCM 声道、采样率、数据长度及非静音幅值，并重新生成包含运行组件的 dist/ 静态构建。完整基线：[JSON](benchmarks/chrome-zh-wasm-single-thread-2026-12-30.json)。

| 指标 | 单线程 WASM SIMD 实测 |
| --- | ---: |
| Worker 冷初始化（已导入权重后） | 184.1 ms |
| 首块 PCM | 3.531 s |
| 合成总耗时 | 13.732 s |
| 音频时长 | 5.16 s |
| RTF | 2.6613 |
| 文字对齐范围 / 官方回调数 | 21 / 21 |
| PCM | 24 kHz 单声道；WAV 16-bit |

当前生成速度约为实时播放速度的 37.6%。需要至少 2.66 倍吞吐提升才能达到 RTF=1（连续预加载还需要余量），不能将首次生成成功等同于连续朗读就绪。下一优先级：固定基线进行多线程 WASM SIMD 实验（COOP/COEP、SharedArrayBuffer、线程池、内存检查），将 RTF 降至 1 以下；再比较 WebGPU 算子迁移成本和真实模型性能。流式播放可缩短首声等待，但不能独自解决吞吐不足。主观中文音质、英文、真实长书阅读、缓存重启复用以及移动端仍需独立实测。
