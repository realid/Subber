# Server 架构

Subber 服务端按职责拆成两个外部服务：

- 音频处理服务：自研 FastAPI 服务，负责 Demucs 人声分离和 Whisper 听译。
- 翻译服务：任意 OpenAI-compatible `/v1` 服务，客户端不关心其具体推理框架。

## 音频服务

音频服务暴露以下 endpoint：

- `/demucs`：只做人声分离，结果可通过 `/demucs/{job_id}/audio` 下载。
- `/transcribe`：只做听译，结果可通过 `/transcribe/{job_id}/result` 下载。
- `/pipeline`：人声分离后听译，结果可下载 SRT 和 vocals WAV。
- `/jobs`：兼容旧客户端，等价于 `/pipeline`。

任务进度通过 `/{endpoint}/{job_id}/events` 的 SSE 流返回。`/health` 只表示 HTTP 服务存活，`/ready` 返回 GPU、模型缓存、队列和磁盘状态。

## 音频预处理边界

客户端固定使用 `source` 上传策略：音频文件直接上传，视频文件只抽取第一条原始音频流后上传。客户端不做 loudness normalization、降噪、人声增强、重采样、声道转换等音频滤镜处理，也不再支持顶层 `audio` 配置项、`audio.filter`、`AUDIO_FILTER` 或 `AUDIO_UPLOAD_FORMAT`。

需要影响听译效果的音频处理应在音频服务端实现，并通过远端协议参数或服务端配置控制，避免同一批处理在不同客户端机器上得到不同输入。

音频服务收到 source 音频后必须先用 ffmpeg 解码到当前阶段需要的格式：Demucs 阶段解码为模型采样率和声道数的 PCM WAV；非 Demucs 听译阶段解码为 16k mono PCM WAV。

## GPU 调度

翻译大模型不再部署在音频服务器上，因此 Demucs 和 Whisper 模型允许同时常驻 GPU。

模型常驻不代表任务并发。音频服务使用单 GPU worker 队列串行执行 Demucs/Whisper 任务，避免多个长音频任务同时占用显存和中间 tensor。

## 服务端队列

音频服务提交 `/demucs`、`/transcribe`、`/pipeline` 或兼容 `/jobs` 后立即返回 job id，并把任务放入单 worker 队列。queued job 的公开状态必须包含：

- `queue_position`: 当前排队位置，从 1 开始；running job 为 0。
- `queue_size`: 当前等待队列长度。
- `endpoint`: 任务来源 endpoint。
- `queued_at`、`started_at`、`completed_at`: 服务端时间戳。

`/ready` 返回 `queue.running`、`queue.pending` 和 `queue.items`，用于客户端判断服务是空闲、忙碌还是排队中。SSE 状态流会在排队位置变化时推送新的 queued 状态。

取消语义：

- queued job 收到 `DELETE /{endpoint}/{job_id}` 后标记为 `cancelled`，并从 pending 顺序表移除。
- running job 收到 DELETE 后设置 `cancelled`；如果当前阶段有子进程，服务端会尽力终止子进程。GPU 内部推理阶段按阶段边界响应取消。
- completed/failed/cancelled job 再收到 DELETE 时执行清理并返回 `deleted`。

## 长音频切分

`/transcribe` 和 `/pipeline` 支持请求级 `segment_*` 参数：

- `segment_enable`: 是否启用长音频切分。
- `segment_seconds`: 目标段长。
- `segment_search_window_seconds`: 在目标切点前后寻找静音的窗口。
- `segment_min_silence_ms`: 作为切点候选的最短静音。
- `segment_silence_threshold_db`: 静音检测阈值。
- `segment_overlap_seconds`: 相邻段的重叠时长。

服务端按静音点切分音频，抽取临时 16k mono WAV 分段，逐段调用 faster-whisper。每段字幕按 `extract_start_s` 回填到原始时间轴，最后按全局时间排序并执行重复过滤。

## 模型缓存

模型缓存按 key 常驻：

- `demucs:<model>`
- `whisper:<model-or-path>`

服务不再在加载 Whisper 时驱逐 Demucs，也不再在加载 Demucs 时驱逐 Whisper。需要释放缓存时应显式调用清理逻辑或重启服务。

## 预加载

服务启动时可通过环境变量预加载模型：

```bash
DEMUCS_PRELOAD=1
DEMUCS_PRELOAD_MODEL=htdemucs_ft
WHISPER_PRELOAD=1
WHISPER_PRELOAD_MODEL=large-v3
```

预加载会增加启动时间，但可以减少首个任务的冷启动等待。

## 幂等

客户端提交任务时的幂等 key 必须包含：

- 音频 SHA-256
- endpoint
- Demucs 参数
- Whisper/VAD 参数
- 分段参数

同一音频使用不同参数时不能复用旧任务结果。
