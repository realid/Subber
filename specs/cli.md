# CLI 设计

Subber 客户端按子命令组织工作流，不再用单个 `--stage` 参数表达不同阶段。

## 命令

- `subber run INPUT...`: 全流程。视频/音频输入执行音频预处理、听译、翻译；SRT 输入只翻译。
- `subber demucs INPUT...`: 只做人声分离。输入必须是视频或音频，输出 `<prefix>.vocals.wav`。
- `subber transcribe INPUT...`: 只做听译。输入必须是视频或音频，输出 `<prefix>.ja.srt`。
- `subber translate INPUT...`: 只做翻译。输入必须是 SRT，输出 `<prefix>.zh.srt`。

## 队列

`INPUT...` 支持多文件。客户端串行处理队列，避免本地 ffmpeg、远端 Demucs/Whisper 和翻译服务同时抢占 GPU 或网络带宽。

默认策略是继续处理后续文件，并在末尾汇总失败项。`--fail-fast` 会在首个失败后停止。

## 输出

- 默认输出前缀来自输入路径，例如 `dir/movie.mp4` 输出到 `dir/movie.ja.srt`。
- `--output-dir DIR` 将所有输出放到指定目录，并保留各输入的文件名前缀。
- `--output-prefix PREFIX` 只允许单文件输入，用于精确指定输出前缀。

## 服务覆盖

客户端通过参数覆盖配置文件，但不改变远端服务实现：

- `--whisper-api URL` 指向自研远端 Demucs/Whisper HTTP 服务。
- `--translate-api URL` 指向任意 OpenAI-compatible `/v1` 服务。
- `--translate-model MODEL` 只改变请求模型名，客户端不关心服务背后的具体推理框架。

## 终端 UI

长任务 UI 保留少量大阶段，用于定位当前阻塞点，不把每个内部动作都提升为标题。

- `准备音频`: 客户端阶段。音频输入直接使用源文件；视频输入只抽取 source 音频流。
- `远端处理`: 远端音频服务阶段。包含上传、输入解码、可选 Demucs 人声分离、可选 vocals 下载。
- `生成字幕`: 远端或本地听译阶段。包含模型加载、分段识别、合并去重和 SRT 下载。
- `翻译字幕`: OpenAI-compatible 翻译阶段。

已完成阶段保留摘要，当前阶段显示进度；服务健康检查成功不单独输出“已就绪”提示，避免长任务日志被低价值状态刷屏。

远端等待状态必须区分正常排队和异常重试：

- server 返回 `queued` 时显示 `排队中 N/M`，并在 SSE keepalive 到达时刷新同一状态行，不重新提交任务。
- SSE 进度流断开时显示 `进度流重连` 和下一次重试秒数。
- SSE 不可用回退轮询时显示 `SSE 不可用，改用 Ns 状态查询`。
- 状态查询失败但仍在重试窗口内时显示 `状态查询重试`。

## Demucs 策略

`run` 和 `transcribe` 都支持 `--demucs off|fast|best|custom`。传入 `.vocals.wav` 时客户端认为音频已经是人声文件，会跳过音频提取和 Demucs，并使用人声分离后的 VAD profile。
