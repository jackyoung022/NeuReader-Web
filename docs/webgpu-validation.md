# NeuTTS Mini 1 WebGPU 验证 · 2026-12-30

## 已完成：真实模型权重的算子准备

沿用授权并校验 SHA-256 的两份官方 Q8_0 GGUF，固定模型快照 `0d00c58515ae2063ef41a9781a64005a0bab6ed0`。不转换或替换 TTS 模型，不上传权重，保持原有 WASM 1/2/4 线程运行组件不变。

本地 GGUF v3 解析与 CPU 参考计算：`npm run model:inspect`，输出 `build/webgpu/gguf-cpu-reference.json`。 [实测归档](benchmarks/webgpu-gguf-cpu-reference-2026-12-30.json) 包含主干 130 个张量（49 个二维 Q8_0 矩阵）、解码器 145 个张量（11 个二维 Q8_0 矩阵）。五个代表矩阵已成功提取：

| 组件 | 张量 | 输出行 × 输入列 |
| --- | --- | ---: |
| 主干 | blocks.0.qkv.weight | 1536 × 512 |
| 主干 | blocks.0.w1.weight | 2048 × 512 |
| 主干 | blocks.0.w2.weight | 512 × 2048 |
| 解码器 | tf.0.qkv | 1536 × 512 |
| 解码器 | tf.0.w2 | 512 × 1280 |

保留原始有符号 int8 权重（每 32 个权重一块），半精度缩放因子精确扩展为 float32，固定有界输入向量；WGSL 按行执行矩阵向量乘积并在 workgroup 内归约。JS CPU 参考结果不等同于优化过的 NeuTTS WASM，也不是真实网络激活。测试每个张量 8 次预热后的派发/队列同步、5 次带输出读回的执行；每次读回检查所有输出有限、最大绝对误差 ≤ 1e-4 + 1e-4 × 最大参考绝对值、相对 L2 ≤ 1e-4。报告记录上传时间、派发/读回中位数、全部试验、适配器信息及 fallback 状态。GPU 计时包含驱动/队列开销，不是纯内核时间。

## 普通 Chrome 算子验证（已通过）

在项目目录运行：

```sh
npm run chrome:webgpu
```

脚本使用现有授权权重、临时独立 Chrome profile，不修改日常浏览器的书架或缓存，输出 `build/chrome-webgpu/latest/report.json`。如果无头 Chrome 无 GPU adapter，尝试普通有窗口的独立 Chrome（不强制开启不安全功能）：

```sh
NEUTTS_GPU_HEADED=1 npm run chrome:webgpu
```

也可以直接在正常 Chrome 中打开 `npm run dev` 的阅读器（http://localhost:4173），确保模型管理内两份权重就绪，在设备能力面板点击「验证 NeuTTS WebGPU 权重算子」。页面显示每个张量是否通过、派发及读回时间；亦可通过 Chrome 验收页使用该测试。这不会下载第二种模型。不要清除日常使用的书架或模型缓存来更新页面；关闭旧页面再打开或硬刷新即可。

此前受限执行环境 Chrome 启动 SIGABRT；2026-12-30 20:47（北京时间）用户正常终端已实测成功，[原始报告归档](benchmarks/chrome-webgpu-q8-2026-12-30.json)。Chrome 159.0.8154.113，Apple / Metal 3，`isFallbackAdapter:false`，headless。五个真实矩阵均满足数值阈值。报告中 `modelInference:false` 明确区分算子和完整推理；`isFallbackAdapter:true` 不能作为硬件加速证据，未知类型也不宣称硬件加速。完整 GPU TTS 尚未实现、未将其设为朗读后端。

## 真实 GPU TTS 移植计划（算子通过后）

1. 根据所固定 NeuTTS 2.0.1 源码与 ggml 提交，对主干自回归生成和解码器计算图逐项记录 tensor type、shape、op 与设备支持；验证布局、注意力、归一化、激活、残差以及各层的精度。
2. Emscripten ggml-webgpu 依赖 Emdawnwebgpu、JSPI 或 Asyncify；NeuTTS 目前的 CPU 后端、CPU 权重缓冲及直接 tensor.data 使用必须改为设备感知；核对同步和跨线程约束。优先移植主干，复用权重、KV cache 和中间张量的 GPU 驻留，避免每算一步的 readback。不能把当前算子探针当成完整运行时。
3. 比较相同真实输入的 logits/中间激活、输出 token 与 PCM，再验证官方中文音色的完整 24 kHz 音频、时间戳、缓存、连续播放和内存消耗。
4. 同一设备、同一权重、语句、音色，独立冷/热测试 WebGPU 与 WASM 4 线程（已验证短句中位 RTF 0.72445），记录首块 PCM、RTF、端到端时延和人工听测；只有真实中文端到端测试通过才开放 GPU 推理，未达标继续使用现有 WASM。


## 真实 WebGPU 算子报告（用户正常终端）

| 张量 | 派发/队列完成中位 ms | 带读回中位 ms | 相对 L2 |
| --- | ---: | ---: | ---: |
| blocks.0.qkv.weight | 0.245 | 0.700 | 9.52e-8 |
| blocks.0.w1.weight | 0.285 | 0.300 | 9.06e-8 |
| blocks.0.w2.weight | 0.2475 | 0.260 | 1.29e-7 |
| tf.0.qkv | 0.285 | 0.285 | 9.40e-8 |
| tf.0.w2 | 0.595 | 0.230 | 1.06e-7 |

最大绝对误差 2.3842e-7，实际 adapter 报告支持 shader-f16、subgroups、timestamp-query。当前算子使用 f32 scale、未使用这些可选加速特性。派发和读回是分别测量的独立试验，不能简单相减；上传时间 0.58–2.93 ms，提示真实计算图中应复用模型权重。该测试不代表模型 RTF 或与优化 WASM 的加速倍数。

## 第二阶段：完整主干前缀 Transformer 前向实验

实际固定模型 metadata：隐藏维 512、8 个注意力头、单头 64、FFN 2048、9 个物理 Transformer block、Z 投影 128。循环配置 `range(a=3,b=6,n=2,use=1)`，所以应用顺序为 `0,1,2,3,4,5,3,4,5,6,7,8`，中间重复组使用真实 loop_gate。模型没有 loop_emb；遇到未支持的配置明确报错。不假定是标准无循环 Transformer。

根据本地固定官方 `minitts.cpp` 中全序列 attention 与最终投影实现、`ops.cpp` 中 half-split RoPE、量化 GELU 的数学定义，编写独立 JS CPU 参考及 WGSL 驻留前向：

- 实际官方 F32 embedding 的 8 个受控行（token ID 1–8，只用于控制测试，不是中文分词结果）。
- 36 个物理 Q8_0 block 矩阵（每层 QKV/O/W1/W2）和真实 LayerNorm、循环门控、最终 Z 投影；逐层执行归一化、Q8 matmul、RoPE、因果多头 attention/softmax、GELU、残差。模型层权重与中间激活驻留 GPU，重复层复用同一权重 buffer；每次完整前向单独提交，层之间不做 JS 读回。
- 对所有 12 次层计算（每次 8×512）及 8×128 投影做逐元素数值校验；最大误差限制 5e-4 × (1+maxRef)，相对 L2 限制 5e-4。5 次前向仅等待队列完成、3 次额外前向带一次集中诊断读回；记录初始化、GPU 分配的权重/激活大小、dispatch 数和耗时。
- 本地 `npm run model:backbone` 已验证 SHA-256、全部 12 层有限激活、8×128 Z 投影。独立 4-token 前缀与 8-token 的前四个位置各层及 Z 投影逐点一致（最大误差 0）。[真实权重 CPU 参考报告](benchmarks/webgpu-backbone-cpu-reference-2026-12-30.json)。一次 Node 标量 CPU 参考耗时 1361.69 ms；不是官方 WASM 耗时。
- 独立参考使用解量化后的数学点积及全序列 F32 attention；官方增量量化路径可能采用 Q8 量化激活、F16 KV、不同累加顺序等，不能将相对独立参考的通过当作与官方 runtime 一致。尚未接入实际中文 tokenization、voice/frame 输入、增量 F16 KV cache、流匹配 head 及声码解码器，未生成 PCM。

在正常终端复测：

```sh
npm run chrome:backbone
# 无头环境无适配器时：
NEUTTS_GPU_HEADED=1 npm run chrome:backbone
```

独立报告目录 `build/chrome-webgpu-backbone/latest/report.json`，不会覆盖前一阶段的算子报告。也可以在 `/chrome-smoke.html` 的「WebGPU 主干前向计算」面板运行。此前受限终端启动 Chrome SIGABRT；用户正常终端 2026-12-30 20:54 北京时间已真实通过，见下文归档。

后续：若上述前缀数值及速度通过，基于真实官方前处理的输入及中间激活做交叉参考，然后实现 KV cache 逐步更新、比较自回归每步 Z；再移植生成 head、decoder（包括自定义 snake、overlap_add 等）。不将前缀 probe 挂成生产朗读设备。继续只使用 NeuTTS，保留原 WASM runtime 和缓存身份。

## 第二阶段真实 GPU 验收通过（20:54 北京时间）

[Chrome 原始报告](benchmarks/chrome-webgpu-backbone-2026-12-30.json)：Chrome 159.0.8154.113，Apple Metal 3 非 fallback 硬件适配器，8 个受控 token、9 个物理层、12 次层应用、最终 Z 投影全通过。末层相对 L2 3.26878e-7；最终 Z 投影相对 L2 4.69731e-7、最大绝对误差 3.8147e-6。实际 135 次 dispatch、不在计算图内读回；GPU 权重 buffers 32,190,472 bytes、激活 buffers 3,985,408 bytes（只统计该实验分配，不是浏览器总内存）。本机一次初始化 262.10 ms；5 次驻留前向中位 4.845 ms，3 次集中诊断读回中位 4.990 ms。独立 JS 数学参考 1354.86 ms，不是 NeuTTS WASM 运行时速度，不能以其比值作为 GPU/WASM 加速比。

## 第三阶段：增量 F16 KV、事件与声学帧

沿用固定官方权重。根据官方量化路径的 `kv_type=GGML_TYPE_F16` 和 `Branch::append` 的位置、BOS、frame、event 输入规则实现实验性独立 GPU graph：

- 12 组独立 KV bank 对应 12 次层应用（不能按 9 个物理块共用缓存）；固定 64 token 容量，总 K+V 1,572,864 bytes（1.50 MiB），仅实验上限。每组 K/V 使用 u32 `pack2x16float` / `unpack2x16float`，无需启用可选 shader-f16。Q 使用 F32；RoPE 按绝对位置计算；attention 限制为当前有效前缀，避免读到后续或重置后的陈旧位置。
- 4-token prefill 与 1-token append 预编译并复用相同权重和 cache，不重新计算历史 token 的投影；每次输入仅追加至当前位置，容量超限和并发调用明确报错。重置仅清逻辑位置，不清整个 buffer，所有读访问由当前长度限制。
- 真实 embedding、BOS、`inp.weight`（96→512）、F16 舍入的 frame 输入、`ev.weight`/bias（128→111 logits）均接入。token/事件 id 和声学帧为受控序列，尚未调用官方中文前处理、音色条件及事件采样/Grammar。
- 以独立全序列 F16 K/V CPU 数学参考做逐 token、逐层、embedding/Z/logits 校验；阈值相对 L2 ≤ 0.002，最大误差 ≤ 0.002 × (1+maxRef)。阈值允许 F16 量化边界与累加差异，不将其解释为官方 runtime 的精度或音质门槛。
- 2 条不同的 12-token 序列实测 CPU 参考通过；4-token 前缀在全部层、128 维 Z、111 维 logits 中逐点相同，最大误差为 0。[真实 CPU 参考](benchmarks/webgpu-incremental-cpu-reference-2026-12-30.json)。GPU 验收执行 4+8 混合、不同序列重置、全单步重放，另做 3 次 prefill 及 24 次单步无诊断读回基准。
- 正常终端 `npm run chrome:incremental`，报告 `build/chrome-webgpu-incremental/latest/report.json`。受限终端 Chrome 启动 SIGABRT；用户正常终端后续真实验收已通过，见第五阶段前的实测归档。

## 第四阶段前置：Flow Head 声学潜变量反馈闭环

真实模型 metadata：Flow Head 4 层 MLP block、宽度 512、Z 条件维度 128、声学潜变量维度 96、4 个 Euler 步。按照官方 `compute_time_emb` 初始化（sample variance 使用 W-1，不对最终 h2 减均值）、`FlowHead::build` 实现独立 CPU 参考和 WGSL：真实频率/时间嵌入、条件投影、SiLU、AdaLN shift/scale/gate、Q8 MLP、残差、最终 F32 投影和 Euler 更新。Flow 内归一化 epsilon 为 1e-6（主干为 1e-5）。时间嵌入常量按官方数学初始化在 CPU 计算，随后上传复用。

已用真实权重 CPU 参考完成三次由主干 Z 与固定种子噪声产生 96 维潜变量、再反馈至主干的闭环（每帧 4 步）；所有潜变量、下一步 Z 和事件 logits 有限。[真实 CPU 参考](benchmarks/webgpu-flow-cpu-reference-2026-12-30.json)。

新增独立 `npm run chrome:flow` 验收：先 GPU prefill，再从实际 GPU 最后一个 128 维 Z 出发，执行真实四步 Flow Head，逐步与同一 Z/噪声的独立 CPU 参考校验速度场及潜变量；把 GPU 产生的 96 维 latent（不是 CPU 参考值）追加到同一增量会话，检验各层及下一个 Z/事件 logits，重复 3 帧。当前实验 Z/潜变量会经过 JS 阶段边界读回再上传，Flow 内不读回；固定噪声、未采样事件、未使用 classifier-free guidance 或官方音色 prompt，未转换声码器帧或输出声音。另测 9 次 Flow 前向无诊断读回耗时。独立报告 `build/chrome-webgpu-flow/latest/report.json`，不覆盖前面已通过的报告。原受限终端 Chrome 启动 SIGABRT；用户正常终端后续真实验收已通过，见下文实测归档。

建议按顺序：
```sh
npm run chrome:incremental && npm run chrome:flow
```

两项均可在 `/chrome-smoke.html` 面板手动执行。若 headless 无适配器，使用 `NEUTTS_GPU_HEADED=1` 分别复测。47/47 单元测试与生产构建通过；原 WASM 文件、正式朗读设备和缓存身份不变。

下一步：核对这两份真实 GPU 报告，接入官方中文前处理输出、官方声音 prompt、事件 Grammar/引导多分支、真实帧后处理和解码器（包括 snake 与 overlap_add）。扩大缓存容量、验证 GPU 跨阶段零拷贝及完整句子/长书 RTF，最后才启用 WebGPU 朗读。CPU 独立参考不等于官方 runtime 或实际中文音质。


## 增量 KV 与 Flow Head：真实 Chrome 测试通过

用户正常终端两份实测均为 pass，使用固定模型快照、Headless Chrome 159.0.8154.113，Apple Metal 3 非 fallback adapter。

- [增量 F16 KV 与事件头实测](benchmarks/chrome-webgpu-incremental-2026-12-30.json)：12 组 KV、64-token 容量、1.50 MiB，4-token prefill 中位 3.345 ms，单步中位 2.9725 ms。混合追加、重置和全单步三组验证全部通过；最大相对 L2 约 0.000182（阈值 0.002）。
- [Flow Head 实测](benchmarks/chrome-webgpu-flow-2026-12-30.json)：4 层、4 步，真实 GPU 产生并反馈 3 个 96 维潜变量；独立 Flow head 中位 3.325 ms。结果不包含自由事件采样/语言、声学解码或完整 TTS 性能。

## 第五阶段：真实模型声学潜变量到 PCM（真实 Chrome 已通过）

新增冷状态 MiniDec 参考和 GPU 计算图。权重仍为同两份 SHA-256 校验的官方 GGUF，不新增模型，不更改现有 WASM 生产后端。

- 主干的 `frames.scale=1.1480170488357544`、`frames.up_t`、`frames.mean`、`frames.down_t` 和实际 `post.tag=affH` 系数完整参与还原 512 维帧；没有把 96 维 Flow latent 直接喂给声码器。
- 解码器 `latent.winv`、`latent.w_rvq`、`norm.mean/std`，真实 Q8 输入投影，2× overlap-add，两层 512 维 RMSNorm/RoPE/因果 attention/SwiGLU Transformer。冷启动限制 48 latent 帧（96 Transformer 位置），不宣称实现滚动 attention 窗口。
- 真实 F32 conv0、四级 SEANet 上采样 8×6×5×4，每级 3 个膨胀残差块（dilation 1/3/9）、Snake、因果卷积、overlap-add、输出 tanh；每 96 维潜变量对应 1920 个 24 kHz 单声道 PCM 样本。
- 同一批实际由 GPU 产生的三个声学潜变量作为独立 JS 数学参考和 GPU decoder 输入；检查 frames、input、upsample、tf0/1、transformer、conv0、stage0–3、pcm 共 12 个检查点。最大绝对误差 ≤ 0.005 × (1+maxRef)，相对 L2 ≤ 0.005，全部数值有限；非静音、长度与振幅检查。GPU 解码中间激活不读回；一次集中诊断 readback 以及 3 次独立无读回试验。GPU 仿射系数以 F32 表达，而原始官方系数 F64；参考以 JS double 运算后写入 F32，不等同官方优化量化激活/快速 Snake 路径。
- 此阶段生成的是受控前缀及固定噪声的**非语言波形**，没有中文文本、真实音色 prompt、自由事件采样、CFG、流式 decoder state 或与原生 runtime 的 PCM 一致性/人工听测证据。仅解码 RTF 不等同端到端 TTS RTF。

本地独立 CPU 验收 `npm run model:decoder` 已通过，[实测归档](benchmarks/webgpu-decoder-cpu-reference-2026-12-30.json)：真实 CPU Flow 产生 3 帧，MiniDec 输出 5760 samples、24 kHz / 0.24 秒，RMS 0.05072、peak 0.27643，前两帧与三帧结果的对应前缀完全一致（maxError=0）；CPU 解码耗时 640.06 ms（JS 参考，不是 WASM 性能）。53/53 单元测试通过，静态构建成功。受限终端 Chrome 测试启动 SIGABRT，未产出实际 GPU PCM；报告保存在单独的 `build/chrome-webgpu-decoder/agent-decoder/report.json`，不覆盖正常终端的测试。

请在正常终端运行：

```sh
npm run chrome:decoder
# 如果 headless 无硬件 adapter，使用有窗口的独立 Chrome：
NEUTTS_GPU_HEADED=1 npm run chrome:decoder
```

输出 `build/chrome-webgpu-decoder/latest/report.json` 与 `neutts-controlled-webgpu.wav`；验收脚本另行验证 Chrome media 解码时长、WAV header、样本数及 SHA-256。可在 `/chrome-smoke.html` 点击「验证 WebGPU PCM 解码」。若数值或 WAV 校验失败，不能报告通过。

下一阶段：官方 WASM 中文前处理与音色条件桥接，事件 grammar/采样和 CFG、真实中文短句生成、滚动解码状态、首 PCM/整段 RTF 及真实听测；达标才接入阅读器的正式 WebGPU 后端。

### 第五阶段真实 Chrome 验收归档

[原始报告](benchmarks/chrome-webgpu-decoder-2026-12-30.json)，Chrome 159.0.8154.113、Apple Metal 3 非 fallback adapter。GPU 实际 Flow latents 经过完整冷状态 MiniDec 与 SEANet 产生 5,760 个 PCM samples（24 kHz，0.24 秒，RMS 0.05066756，peak 0.27607766）。12 个检查点均通过 0.005 阈值；PCM 最大绝对误差 6.76513e-6，相对 L2 2.27006e-5。GPU 解码中位 7.045 ms，**仅解码 RTF 0.029354**，3 次试验 7.185/7.025/7.045 ms，setup 781.88 ms。真实浏览器 WAV 解码时长 0.24 秒，文件 11,564 bytes，SHA-256 已复核为 `9cdcce8242cd8d58e0f43acee8978e89a419781ad9a7562cb6b2da0e7c3c268c`。这些数据来自受控短波形、不含正常中文句子与音色 warm-up，不等于完整 TTS RTF。

## 第六阶段：官方中文前处理、实际音色条件 GPU prefill

新增独立 `wasm/frontend.cpp` 与 CMake frontend target，直接调用固定 NeuTTS v2.0.1 的 `neutts_written_text`、`ChineseNormaliser::Process`、`quote_map`、`whitespace_units`、`make_prompt`、`load_voice` 和 `Generator::x_of_y`。复用官方原始资源与 backbone，不运行 CPU 声学生成/解码、不使用其他模型、不把 GGUF 发送给服务器。前处理 ABI 导出实际语言/timestamp prefix、参考/目标文本 token、语音 stream、96-D 潜变量、原始 512-D 参考帧、目标单位与官方生成设置；原始参考帧只留在本地进程，不写入报告。单独编译到 `public/neutts-frontend/`，生产 WASM 1/2/4 线程、manifest 及缓存键不变；前处理部署仅在实验验收时按需加载。重建命令 `npm run frontend:build`。

实测 [前处理及独立 CPU 参考报告](benchmarks/webgpu-prompt-cpu-reference-2026-12-30.json)：

| 输入 | 官方音色 | 目标文本 tokens | 参考 voice frames | 真实 prefill tokens |
| --- | --- | ---: | ---: | ---: |
| 清晨的阳光照进书房。 | Mei | 28 | 45 | 190 |
| 清晨的阳光照进书房。 | Wei | 28 | 43 | 205 |
| 2026年12月30日。 | Hao | 35 | 48 | 204 |

中文标准化、真实分词和音色切换都在 Node 中使用已编译官方 WASM 实际运行通过。主要测试 Mei：9 个朗读单位，2 prefix tokens、84 文本 tokens（其中 56 参考 transcript、28 目标）、BOS、103 个参考 stream 元素，其中 44 个真实声学帧，最后 END 位置 102。真实模型 settings 显示 temperature=0.3、text guidance=1、voice guidance=0.3、reference gap=true、流匹配 4 steps、首单位时长下限 8 个 20 ms slot（第一个 duration 的可采样下限）。Node 实测前处理（包括模型初始化、三个输入与 JS 权重解析）约 257 ms，190-token 独立 JS CPU 前缀参考约 38.18 秒；非生产 WASM 速度。实际 reference gap 101 个类别概率归一化成功（sum=1.00000000368）。尚未采样间隔。

`src/webgpu-prompt.js`：由官方 prompt 构造 conditional 和无参考声音的分支前缀，后者是 conditional 在 BOS 结束的因果前缀，故复用同一 KV 会话读取 BOS 的 Z/logits，再执行官方末次 END 为止的 reference 事件/帧。验证 16/4/1-token 批量和 256-token cache，对所有前缀的 embedding、12 层、Z、111 logits 比较独立 CPU 数学参考；原始 4/1 图不变。由两分支实际 GPU Z 和 logits 在阶段边界计算 voice CFG=0.3 与 101 项 reference-gap 概率，并验证与独立 CPU 参考一致。实际生成时还需要两个独立/分叉 KV 会话。额外测整个 prefix 无诊断读回的执行时间，不是 TTS RTF。辅助 Wei/Hao 输入验证前处理与 voice 切换，不运行它们的 GPU 前缀。

正常终端测试：
```sh
npm run chrome:prompt
# 如果没有无头 GPU adapter：
NEUTTS_GPU_HEADED=1 npm run chrome:prompt
```
也可在 `/chrome-smoke.html` 运行「验证中文与音色条件 GPU prefill」。独立报告 `build/chrome-webgpu-prompt/latest/report.json`；受限终端 Chrome 仍启动 SIGABRT，GPU 图尚待该实测。57/57 单元测试及静态构建已通过。

此阶段没有生成中文 PCM、自由采样、参考间隔重建、事件 grammar、生成分支 KV 分叉或滚动 decoder warm-state。下一轮需实现 reference-gap 根据官方状态机重建，双分支 CFG 自由事件采样，扩充生成容量、真实音色解码 warm-up/rolling attention/卷积尾部状态，先短语、后完整中文句子。CPU 数学参考不能替代官方完整音质对比。

### 第六阶段真实 Chrome 验收归档

用户正常终端测试 pass，[实际报告](benchmarks/chrome-webgpu-prompt-2026-12-30.json)。Chrome 159.0.8154.113、Apple Metal 3 非 fallback，真实 Mei 中文条件共 190 token/87 token 无声音分支。19 批逐层校验通过；GPU prefill 168.625 ms（无诊断读回），CFG Z 与 logits 相对 L2 分别约 2.65e-5、1.88e-5，reference-gap 分布相对 L2 3.31e-5。未采样间隔或生成语音。

## 第七阶段：真实中文自由生成与预热解码（GPU 端到端待实测）

新增端到端实验 `npm run chrome:speech`：
- 固定原文「清晨的阳光照进书房。」、官方 Mei 音色、官方 WASM 前处理；仅使用已授权的 NeuTTS Mini 1 两份权重，前处理不执行 WASM 语音生成。
- 两个独立 1024-token GPU F16 KV 会话，16/4/1 token prefill，实际 Z/logits 阶段边界读回并在 JS 执行 voice CFG 0.3。按官方 reference-gap 分布采样 101 个时长类别，补齐参考帧与官方 pause stand-in。按 20ms slot 实现 timed Grammar：首单位时长下限、START/DUR/END、间隔、FRAME、EOS，严格检查完整朗读单位数。固定 JS 随机种子 2026；采样分布对应官方算法，但不是官方 MT19937 seed 序列。
- 真实 Flow Head 4 步以 GPU Z/噪声生成模型潜变量，再反馈给两个 GPU 分支；无 teacher-forced 目标声音、无 WASM 推理回退。GPU 生成后根据官方声学帧还原执行 MiniDec；参考原始 512 维 y 预热至多 72 帧，96 位置滑动注意力窗口，SEANet 只保留所需的 10 帧参考尾部，输出时移除全部预热 PCM 与第一单位开始前静音。该实现为短句批量解码，不是流式滚动状态；F32 数学/量化与官方优化 runtime 不保证逐样本一致。
- 只在第一次 Flow frame 中保留独立 CPU 检查输入；完成后对 12 个解码器检查点做同一 GPU 实际生成 latent 的完整独立 CPU 参考比较。CLI 重放事件语法，检查完整 EOS/9 朗读单位、非静音、24kHz 单声道 16-bit WAV、Chrome media decode 与实际 SHA-256；拒绝 fallback adapter、截断音频和不完整报告。
- CPU 实际权重全链路参考 `npm run model:speech` 已实测通过，[实际报告](benchmarks/webgpu-speech-cpu-reference-2026-12-30.json)：9/9 单位，实际采样 11 个 gap slot、1 个预填 pause frame、23 个 Flow 生成帧，共 24 帧，EOS；去除 3840 samples 领先静音后 42240 samples、1.76 秒、24 kHz。未裁剪振幅 RMS 0.1325、peak 0.5566。独立 CPU 增量检查 4-token Z/logits 与全前缀参考 maxError 均为 0；本地 CPU 数学参考耗时不用于 GPU 或 WASM RTF。波形 `build/webgpu/speech-cpu/neutts-cpu-zh.wav`。
- 当前实验短句最多 64 帧；达到上限拒绝输出截断音频。生成和解码阶段仍存在边界 CPU 读回，且解码图使用中间 scratch buffers。RTF 为 prefill+自由生成+解码（含集中诊断读回）/实际裁剪后音频时长；coldRTF 另计模型准备/编译，首音频为整句批量生成就绪时间，不是流式首包。独立 CPU 数值验收耗时另计；主观听测尚未完成。
- 62/62 单元测试及静态构建通过；受限终端 Chrome 在启动时报 SIGABRT，未执行此新 GPU 图，错误报告 `build/chrome-webgpu-speech/agent-checked/report.json`。已有正常终端报告未被覆盖。正式阅读器仍保留 WASM mt4 优先策略。

正常本机终端：
```sh
npm run chrome:speech
# 若 GPU 适配器不可用：
NEUTTS_GPU_HEADED=1 npm run chrome:speech
```
输出 `build/chrome-webgpu-speech/latest/report.json`、`neutts-webgpu-zh.wav`。必须通过真实 Chrome 硬件 GPU 数值与解码验收，并人工试听确认 9 字中文内容、自然度、Mei 声音后，才能开始完整短句性能、流式分块及生产 Worker/连续阅读接入。

### 第七阶段真实 Chrome 中文端到端验收通过

[原始实测报告](benchmarks/chrome-webgpu-speech-2026-12-30.json) 已核对报告语法、完整 EOS、WAV 文件长度及 SHA-256。Chrome 159.0.8154.113、Apple Metal 3 非 fallback 适配器，官方 Mei 音色，9/9 单元、24 帧（23 目标 Flow 帧 + 1 pause frame），42240 个有效样本，24 kHz / 1.76 秒，WAV SHA-256 `e9b0c00b7d74dd61c409b5f75ba8f84029b70676268ba37c4716bff9e6f0420b`。

| 实测指标 | 时间 |
|---|---:|
| 双分支 prefill | 338.875 ms |
| 自由事件与声学帧生成 | 1317.470 ms |
| GPU 解码（含诊断读回） | 78.725 ms |
| 计算合计 | 1735.070 ms |
| 从冷启动到整句 PCM | 3081.415 ms |
| 计算 RTF | 0.985835 |
| 冷启动 RTF | 1.750804 |

首个 Flow frame 相对 L2 约 1.56e-7，最终 PCM 相对 L2 约 8.55e-6；十二个解码检查点全部通过。主观听测仍未记录。既有四线程 WASM 中位 RTF 0.724 来自**不同文本长度和测试计时口径**，不是同一输入的公平 GPU 比较，也不能据此声称 GPU 已比 WASM 更快。

## 第八阶段：WebGPU 正式阅读器实验选项、性能与缓存

阅读器现支持手动选择 GPU · WebGPU（实验）。使用同一个官方 NeuTTS Mini 1 模型，保留 WASM 1/2/4 线程及原有缓存；优先默认原来的 WASM 能力策略，不仅根据 WebGPU 能力自动推断性能。GPU 只有在已部署前处理资源且检测到非 fallback 适配器时启用；Worker 内再次确认硬件 GPU。GPU 错误明确提示，不偷偷调系统语音、其他模型或 WASM 声学生成。

- 正式 `NeuralSpeech` API 的专用 Worker 通过 `webgpu-reader.js` 延迟初始化 GPU，复用官方前处理、声学主干 KV 缓存分配、Flow Head、MiniDec 权重和有限的解码 pipeline cache；每个独立片段重置 KV 逻辑位置，释放解码图的激活缓冲，不复用上一句的历史。
- 双分支追加异步提交，新增 2-token 图，将与 logits 无关的强制 START/END 事件与前一事件/帧合并。实际固定权重 CPU 数学参考 `npm run model:speech -- --reader-merge` 通过，事件流、全部单位时间戳及 WAV SHA-256 与未合并的独立 CPU 参考完全一致（`db3f0a978fffda1798be942d3f10187ddbd10ee40a4ceba4018a0228037cf8c2`）。[报告](benchmarks/webgpu-speech-reader-merge-cpu-2026-12-30.json)。这验证采样逻辑，不能代替新 2-token GPU 图实测。
- 正式阅读器不执行验收专用 CPU Flow/解码全检查点参考；只集中读回 PCM。实际 GPU 权重继续按 SHA-256 验证。首次片段解码图仍需建立；后续复用 GPU 权重、限量 pipeline cache，尚未优化成真正持续状态声码器。
- 用官方 normalized 单位数和 typicalFrames 估算安全片段长度；优先标点/词语/空格分界，保护日期、数值小数、拉丁词和 UTF-16 代理对。最多 64 生成帧，超限时安全拆分后重新生成；若不可分段则明确报错，不输出截断句。四段连续测试文本和中文、数字、多音字、混排、英文测试用例已用实际官方前处理验证分段保留原文，未执行全部 GPU 音频/质量验收。
- 每个完成 EOS 的独立片段生成 PCM 后即可分块传输和播放；原始段落的缓存键、书签索引、原文 UTF-16 偏移不变。GPU 事件 slot 转正式 source-aligned 时间戳；预取 relay 随 PCM 保存/重放片段的真实对齐数据，允许整段尚未合成时高亮已到达的字。难以无歧义映射的数字/混排不臆造字级时间戳。分块粒度是完成片段，不是声码器逐帧流式；提前播放时进度按原文位置估计，完整 PCM 到达后采用实际播放进度。
- 独立 GPU 运行身份由前处理 identity 与 `neutts-mini-webgpu-reader-v1` 哈希生成；和 WASM 缓存隔离，GPU 重载后可命中此前实际 GPU 音频。不因后端切换复用其他后端音频。

### 本机验收命令

```sh
# 真实 Worker 单段中文 + 分片 PCM 与最终 WAV 一致
npm run chrome:gpu-smoke

# 推荐优先执行：真实 Worker 连续 4 段、6 个独立标点/emoji 跳过、
# 两段预取、暂停/恢复、同一 Worker 复用、刷新后缓存命中
npm run chrome:gpu-reader

# 两种后端使用同样 baseline 原文与 Mei 音色，顺序执行两轮冷启动
npm run chrome:gpu-compare
# 需要普通窗口：NEUTTS_GPU_HEADED=1 npm run chrome:gpu-reader
```

报告路径：`build/chrome-reader/webgpu/latest/report.json`（连续）；`build/chrome-perf/webgpu/baseline/stream-latest/`（单段音频和报告）；`build/chrome-perf/compare-*.json`（对比聚合）。页面可直接选择 WebGPU 后端，运行真实推理测试覆盖中文/英文；主观音质及英语真实 GPU 合成仍待验收。

70/70 单元测试通过，静态 PWA 构建成功。受限终端实际尝试 `NEUTTS_SMOKE_RUN=agent-gpu-reader npm run chrome:gpu-reader`，Chrome 启动 SIGABRT；失败报告单独保存，**正式 Worker 的重复推理、连续播放、性能和真实 GPU Cache 验收仍待本机正常 Chrome**。上一轮真实端到端 GPU 成果不受影响。

### 第八阶段真实 Chrome 验收通过（自然停顿改动前）

正常终端报告已核对并存档：[连续朗读报告](benchmarks/chrome-webgpu-reader-2026-12-30.json)、[GPU / WASM mt4 对比](benchmarks/chrome-webgpu-wasm-mt4-compare-2026-12-30.json)。Chrome 159.0.8154.113，非 fallback 硬件 GPU。连续播放四段均为真实 WebGPU 推理，同一 Worker，6 个独立符号跳过，内部缓冲 0 次、内部排程间隙 0 ms；刷新后 4/4 缓存命中且未初始化 Worker。本轮同输入比较两种后端各 2/2 通过，四个 WAV 文件大小及 SHA-256 均核对一致。

| 指标（同 baseline 文本、Mei，各两轮） | WASM mt4 | WebGPU |
| --- | ---: | ---: |
| 中位 RTF | 0.7281 | 0.5427 |
| 中位首音频等待 | 1025.53 ms | 1081.67 ms |
| 音频长度 | 5.16 s | 4.60 s |

WebGPU 的中位 RTF 低约 25.5%，首音频稍慢；音频时长不同，样本较少，不代表所有设备或长书的表现。尚无主观音质结论，默认后端仍保留原有 WASM 能力策略。

### 自然停顿与连续播放调度修正

上面连续报告的三个段间排程间隔仅约 82.7、82.7、89.3 ms。为避免朗读太急，播放层现在对真正的文本边界添加独立于模型和推理后端的、按 Web Audio 时钟计量的有意停顿：

| 边界 | 自然档（默认） |
| --- | ---: |
| 技术长度切分 | 120 ms |
| 分句 | 220 ms |
| 句子 | 380 ms |
| 自然段 | 850 ms |
| 标题前后 | 1050 ms |
| 章节 | 1500 ms |

只采用最强的一个结构边界，不叠加；跳过独立符号后再比较两个有效朗读项。紧凑/自然/舒缓/关闭额外停顿倍率分别 0.6 / 1 / 1.5 / 0。所选额外停顿保持实际秒数、不随语速改变；不修改模型 PCM，也不使现有缓存失效，句内声学分片仍无新增空白。预取继续运行，暂停时音频时钟冻结，停止/跳转立即取消等待。选区朗读及章节导出采用相同规则；导出使用 24 kHz 零样本。剩余时间估算计入额外停顿。

新版 `npm run chrome:gpu-reader` 及 `npm run chrome:reader` 复用相同真实四段和模型缓存验证，额外测量句间、段间、章间三个计划停顿（共 2730 ms）、超出计划的排程等待，以及在段间停顿中暂停/恢复。计划停顿不是实际合成缓冲中断；旧报告保留作修改前基线，人工听感仍需确认。

新版 76/76 单元测试通过；PWA 静态构建成功。尝试 `NEUTTS_SMOKE_RUN=agent-pause npm run chrome:gpu-reader` 时 Chrome 在受限终端启动 SIGABRT，尚未完成新版真实浏览器验收，错误独立保存在 `build/chrome-reader/webgpu/agent-pause/report.json`，没有覆盖正常终端的已通过结果。刷新阅读器后可直接试听不同停顿档位。
