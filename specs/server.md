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

## GPU 调度

翻译大模型不再部署在音频服务器上，因此 Demucs 和 Whisper 模型允许同时常驻 GPU。

模型常驻不代表任务并发。音频服务使用单 GPU worker 队列串行执行 Demucs/Whisper 任务，避免多个长音频任务同时占用显存和中间 tensor。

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
