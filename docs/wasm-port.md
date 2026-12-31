# NeuTTS Mini 1 浏览器移植 / 验收

## 1. 当前边界

官方模型是约 37M 参数语音主干 + 约 10.7M 参数音频解码器，Q8_0 GGUF 两份文件总计 78,536,544 bytes。官方原生 C API 提供中文文本前处理、声音和流式音频/词回调。GGUF 只是权重格式，WebGPU 或 WebAssembly API 本身不能直接运行此模型。项目已使用官方 v2.0.1 源码构建自己的浏览器运行包，并通过 Chrome 中文单样本验收（非官方发布浏览器包）。

优先使用 CPU WASM SIMD：复用官方文本归一化、中文 G2P、采样、decoder 与 C API，先进行单线程实验，避免直接重新实现音质敏感的前处理。WebGPU 要在真实 WASM 基线建立后，再测算哪些算子适合 GPU，并为主干/decoder 实现经过数值与音频一致性验证的计算路径。不能将显卡适配器检测或矩阵微基准当作模型推理结果。

## 2. 构建实验

推荐先使用 `npm run chrome:prepare`，自动完成官方 v2.0.1、SDK、ICU 数据准备、WASM 编译和第一次 Chrome 真实合成。详见 [Chrome 中文里程碑](chrome-milestone.md)。以下为手动构建的等价流程。

在正常本地终端安装 Emscripten SDK（[官方安装指南](https://emscripten.org/docs/getting_started/downloads.html)），激活 SDK，准备官方 NeuTTS 2.0.1 对应的源代码及依赖（递归初始化 submodule）。源码如未公开完整或存在不支持 wasm32 的原生组件，应先向上游确认是否提供 Web 支持；不要试图把 dylib 当作 WASM，也不要下载任意未知运行组件。

设置以下目录为已授权官方资源。示例仅适用于已经安装原生 NeuReader 插件的本机：

```sh
export NEUTTS_SOURCE=/path/to/official/neutts-source-2.0.1
export NEUTTS_DATA="$HOME/code/JackOBSIDIAN/.obsidian/plugins/neutts-reader/runtime/macos-arm64/neutts-data"
export NEUTTS_VOICES="$HOME/code/JackOBSIDIAN/.obsidian/plugins/neutts-reader/runtime/macos-arm64/voices"
export NEUTTS_LICENSES="$HOME/code/JackOBSIDIAN/.obsidian/plugins/neutts-reader/runtime/macos-arm64/licenses"

npm run wasm:probe
node scripts/icu-prepare.mjs
npm run wasm:build
npm run chrome:smoke
```

`wasm/CMakeLists.txt` 是项目独立移植配置，已实测完成 Chrome WASM 组件构建（不是上游官方浏览器支持声明）。固定 ICU 78.3 的精简数据由主机 icupkg 生成，再用可移植 C 数据符号取代主机汇编；GGUF 使用官方文件读取路径，而非原生 mmap。若官方 CMake 未暴露 `neutts` 静态库目标，须按该版本构建配置调整；如果使用平台汇编、原生文件映射、线程或依赖不支持 Emscripten，要在独立 upstream checkout 中修复后重试。不要替换成其他 TTS、不要编译虚假的合成器。

桥接函数按真实官方 API 设计，包括：
- `nr_open`：关闭原生神经引擎与遥测，加载 GGUF 和文本前处理资源。
- `nr_synth`：打开官方音色，处理真实 PCM 与文字时间戳回调，模型截断按错误处理。
- `nr_close`：释放资源。
- `nr_version`：加载时检查官方版本。

成功构建需要产生 `public/neutts-runtime/neutts.mjs`、`neutts.wasm`、`neutts.data` 及带运行组件指纹的 manifest。构建时携带上游许可文件，发布前审查实际许可与资源清单（尤其声音许可与商业限制）。权重不包含在构建内。需要使用 Web Worker 部署，不将合成请求发往服务器。

初始移植采用单线程 SIMD；多线程 SIMD/SharedArrayBuffer 是下一项优化，需 COOP/COEP、浏览器兼容测试以及限制内存。不应先假定移动浏览器可承载该运行时。

## 3. 真实浏览器验收（中文单样本已通过）

已通过 Chrome 中文 Mei 单样本合成、模型导入、WAV 解码；RTF 2.6613。详见 [实测记录](verification.md)。以下为持续回归和剩余验收事项。

1. `npm run chrome:smoke` 可先自动检查中文 NeuTTS 的真实 PCM 与浏览器 WAV 解码；然后 `npm run dev`；确认运行组件状态为已部署。通过本地手动导入授权 GGUF 或官方下载初始化模型。
2. 点击「运行真实推理测试」，不使用缓存合成三段原始中英文样本。记录冷 Worker 初始化耗时、模型首块 PCM、合成总耗时、音频时长、RTF（合成耗时 / 音频时长）、可靠对齐范围数量。初始化时间包括读取校验模型和加载运行组件；首块 PCM 不等于实际播放首声。
3. 播放示例与自己的书，听测中文声调、多音字、数字、日期、英文混读和长句是否正确；对比原生基线（相同模型、音色、输入），检查语义与音色是否一致。
4. 连续阅读至少 30 分钟，观察段间停顿、缓存命中、暂停恢复、内存、电量、移动端锁屏行为。必要时采集 Chrome Performance / Memory。目标：典型设备上 RTF < 1；没有实际数据不得声称达到目标。
5. 执行生产构建，在 Chrome/Edge 与 Safari/iOS 安装、断网刷新、重新打开本地图书、检查模型与音频缓存。第一次模型和运行组件尚未下载时不能离线朗读。后台/锁屏音频受操作系统政策限制。
6. 测试超额存储、拒绝下载、错误权重、下载取消、初始化失败、推理取消及重新加载。所有失败应显式可见，不允许自动切换到其他语音。

WebGPU 实际模型性能测试要等计算后端完成。当前界面刻意禁用 WebGPU 推理选项，只展示设备支持状态。

## 4. 后续 P2

- 整书导出作为流式文件写入或按章打包，避免把超长 PCM 堆在浏览器内存。
- 自动跨设备同步需选择存储方案与认证/加密策略。当前 JSON 迁移只存匹配图书的阅读位置、书签，需要目标设备重新导入相同文件。
- 章节生成式总结、对话需要独立语言模型或明确授权的服务；NeuTTS 专用于合成语音。当前不引入其他模型，仅提供提取式摘要与本地原文检索。
