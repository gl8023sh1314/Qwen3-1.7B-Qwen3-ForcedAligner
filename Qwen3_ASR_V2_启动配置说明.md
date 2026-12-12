# Qwen3 ASR V2 启动配置说明

适用于 `qwen3_asr_unified_server_optimized.py`（现版）和 `qwen3_asr_unified_server_v2.py`（V2）的非流式文件接口。`/api/transcribe_with_timestamps` 先识别再对齐，`/api/align` 使用调用方提供的文本，直接进入对齐流程。两个接口共享文件请求名额和对齐资源。

## 一、并发能力对比

下表按单个服务进程的默认配置列出。**在途请求数**涵盖上传、解码、排队、识别和对齐，实际每秒完成量取决于音频长度、硬件和其他业务负载。

| 项目 | 现版 optimized | V2 |
|---|---:|---:|
| 最大在途文件请求数 | 4 | 8 |
| 同时执行文件 ASR 的请求数 | 1 | 2 |
| ASR SDK 单次调用内部批次上限 | 8 | 8 |
| ForcedAligner 每批最多处理 | 1 条 | 4 条 |
| 对齐推理线程数 | 1 | 1 |
| 对齐等待队列 | 受总在途数约束 | 另设 8 条上限，仍受总在途数约束 |
| 动态凑批窗口 | 逐条处理 | 10 ms |
| 多条合批音频预算 | — | 补齐后 120 秒 |
| 分时长调度 | 逐条处理 | 按时长区间合批 |
| 批量推理异常 | 单条失败 | 拆批重试至单条 |
| FFmpeg 解码 | asyncio 默认线程池 | 与后处理共用 4 个专用线程 |
| 在途名额或等待队列已满 | HTTP 429 | HTTP 429 |
| ASR 排队超时 | 60 秒 | 60 秒 |
| 对齐排队超时 | 60 秒 | 60 秒 |
| ASR 引擎单次结果等待上限 | 180 秒 | 180 秒 |
| ASR 推理超时响应 | 可能误报 HTTP 429 | HTTP 504 |
| 排队耗时日志 | 仅有阶段执行和总耗时等指标 | 增加 ASR 排队、对齐排队、凑批耗时与实际批次大小 |

两个阶段分别计算排队时间，排队超时返回 HTTP 429。V2 对齐排队时间包含等待预加载及凑批的时间。已开始的对齐推理没有单独的执行超时，整个请求可能超过 60 秒。

## 二、业务限制对比

| 项目 | 现版 optimized | V2 |
|---|---|---|
| 单个音频文件上限 | 32 MiB | 32 MiB |
| HTTP 请求体上限（含 multipart 开销） | 33 MiB | 33 MiB |
| 单条音频时长上限 | 300 秒（5 分钟） | 300 秒（5 分钟） |
| 每次请求处理的音频 | 1 个 `file` | 1 个 `file` |
| 内部音频格式 | 16 kHz、单声道、Float32 | 16 kHz、单声道、Float32 |
| 模型输入最少采样点 | 400，不足补零 | 400，不足补零 |
| FFmpeg 解码超时 | 60 秒 | 60 秒 |
| `context` 长度上限 | 4096 字符 | 4096 字符 |
| `/api/align` 输入文本上限 | 65536 字符 | 65536 字符 |
| 文件 ASR 最大生成量 | 1024 token | 1024 token |
| vLLM 默认最大模型上下文长度 | 32768 token | 32768 token |
| 时间戳末尾允许超出音频时长 | 80 ms，超出部分裁至音频末尾 | 80 ms，超出部分裁至音频末尾 |
| 对齐模型启动预加载等待 | 60 秒，超时转后台 | 60 秒，超时转后台 |
| 服务层长音频自动切分 | 整段对齐 | 整段对齐 |

300 秒是接口接收上限。长音频仍需验证整段对齐的显存占用和准确性，语速较快的录音可能触及 1024 token 的生成上限。

## 三、V2 动态批处理限制

| 单条音频时长 | 现版每批 | V2 默认每批最多 | 调度方式 |
|---|---:|---:|---|
| ≤ 15 秒 | 1 | 4 | 同区间合批 |
| > 15 且 ≤ 30 秒 | 1 | 4 | 同区间合批 |
| > 30 且 ≤ 60 秒 | 1 | 2 | 同区间合批，最多 2 条 |
| > 60 且 ≤ 180 秒 | 1 | 1 | 独立执行 |
| > 180 且 ≤ 300 秒 | 1 | 1 | 独立执行 |

调度器以最早入队的请求为首条，在同一区间寻找可合批的任务。达到批次上限或凑批窗口结束后提交。GPU 忙时请求仍需排队。一个推理线程每次执行一个批次，长音频可能延长后续请求的等待时间。

- **音频预算**按最长音频时长 × 批内条数计算。默认 120 秒，例如 4 条最长为 30 秒的音频刚好达到预算。单条独立执行时可超过预算，仍受 300 秒上传时长限制。
- **文本预算**按最长文本字符数 × 批内条数计算，上限为 8192。单条文本超过 4096 字符时独立执行。
- **失败处理**采用二分拆批重试。单条仍失败时返回识别文本、空时间戳和 `timestamp_status=alignment_failed`。

## 四、启动环境变量

在已准备好模型和依赖的服务目录中，选择一组命令执行。每组均列出完整的相关配置，可直接用于新终端或覆盖上一次启动的设置。

### 现版默认配置

```bash
export QWEN_FILE_ASR_CONCURRENCY=1
export QWEN_FILE_MAX_INFLIGHT=4
export QWEN_FILE_ASR_MAX_BATCH_SIZE=8
export QWEN_FILE_QUEUE_TIMEOUT_SECONDS=60
export QWEN_ALIGNER_PATH=/data/model/asr/Qwen3-ForcedAligner-0.6B
export QWEN_ALIGNER_LANGUAGE_POLICY=zh-en

python qwen3_asr_unified_server_optimized.py
```

### V2 默认配置

首次部署可用这组参数。

```bash
export QWEN_FILE_ASR_CONCURRENCY=2
export QWEN_FILE_MAX_INFLIGHT=8
export QWEN_FILE_ASR_MAX_BATCH_SIZE=8
export QWEN_FILE_QUEUE_TIMEOUT_SECONDS=60
export QWEN_ALIGN_BATCH_SIZE=4
export QWEN_ALIGN_BATCH_WAIT_MS=10
export QWEN_ALIGN_BATCH_MAX_AUDIO_SECONDS=120
export QWEN_ALIGN_QUEUE_SIZE=8
export QWEN_DECODE_WORKERS=4
export QWEN_ALIGNER_PATH=/data/model/asr/Qwen3-ForcedAligner-0.6B
export QWEN_ALIGNER_LANGUAGE_POLICY=zh-en

python qwen3_asr_unified_server_v2.py
```

### V2 高并发候选配置

该配置尚未在目标 GPU 上压测。启用时需核对显存峰值、有效吞吐和流式响应延迟。

```bash
export QWEN_FILE_ASR_CONCURRENCY=4
export QWEN_FILE_MAX_INFLIGHT=16
export QWEN_FILE_ASR_MAX_BATCH_SIZE=8
export QWEN_FILE_QUEUE_TIMEOUT_SECONDS=60
export QWEN_ALIGN_BATCH_SIZE=4
export QWEN_ALIGN_BATCH_WAIT_MS=10
export QWEN_ALIGN_BATCH_MAX_AUDIO_SECONDS=120
export QWEN_ALIGN_QUEUE_SIZE=16
export QWEN_DECODE_WORKERS=4
export QWEN_ALIGNER_PATH=/data/model/asr/Qwen3-ForcedAligner-0.6B
export QWEN_ALIGNER_LANGUAGE_POLICY=zh-en

python qwen3_asr_unified_server_v2.py
```

### V2 单条对齐回退配置

保留 V2 服务，关闭跨请求对齐合批，并将文件并发调整到现版默认水平。

```bash
export QWEN_FILE_ASR_CONCURRENCY=1
export QWEN_FILE_MAX_INFLIGHT=4
export QWEN_FILE_ASR_MAX_BATCH_SIZE=8
export QWEN_FILE_QUEUE_TIMEOUT_SECONDS=60
export QWEN_ALIGN_BATCH_SIZE=1
export QWEN_ALIGN_BATCH_WAIT_MS=0
export QWEN_ALIGN_BATCH_MAX_AUDIO_SECONDS=120
export QWEN_ALIGN_QUEUE_SIZE=8
export QWEN_DECODE_WORKERS=4
export QWEN_ALIGNER_PATH=/data/model/asr/Qwen3-ForcedAligner-0.6B
export QWEN_ALIGNER_LANGUAGE_POLICY=zh-en

python qwen3_asr_unified_server_v2.py
```

## 五、环境变量详细说明

下表中的“—”表示现版未读取该变量。启动时读取配置，调整后需重启服务。

| 环境变量 | 现版默认值 | V2 默认值 | 作用与取值 |
|---|---|---|---|
| `QWEN_FILE_ASR_CONCURRENCY` | `1` | `2` | 同时执行文件 ASR 的请求数，最低为 1。 |
| `QWEN_FILE_MAX_INFLIGHT` | `4` | `8` | 两个文件接口共享的在途上限，实际值至少等于 ASR 并发数。 |
| `QWEN_FILE_ASR_MAX_BATCH_SIZE` | `8` | `8` | SDK 单次调用内部的批次上限，最低为 1。跨请求并发由 ASR 并发数控制。 |
| `QWEN_FILE_QUEUE_TIMEOUT_SECONDS` | `60` | `60` | ASR、对齐分别计时的排队上限（秒），须大于 0。 |
| `QWEN_ALIGN_BATCH_SIZE` | — | `4` | 每批对齐请求数上限，正整数。设为 1 启用单条模式。 |
| `QWEN_ALIGN_BATCH_WAIT_MS` | — | `10` | 凑批窗口（毫秒），从最早请求入队起算。可设为 0，须小于排队超时换算后的毫秒数。 |
| `QWEN_ALIGN_BATCH_MAX_AUDIO_SECONDS` | — | `120` | 多条合批的音频预算（秒），按补齐后计算，须大于 0。 |
| `QWEN_ALIGN_QUEUE_SIZE` | — | `8` | 等待对齐的请求数上限，正整数。已提交推理的批次另计。 |
| `QWEN_DECODE_WORKERS` | — | `4` | FFmpeg 解码与时间戳后处理共用的线程数，正整数。 |
| `QWEN_ALIGNER_PATH` | `/data/model/asr/Qwen3-ForcedAligner-0.6B` | `/data/model/asr/Qwen3-ForcedAligner-0.6B` | ForcedAligner 本地模型目录。 |
| `QWEN_ALIGNER_LANGUAGE_POLICY` | `zh-en` | `zh-en` | 对齐语言策略，可选 `zh-en` 或 `strict`。 |
