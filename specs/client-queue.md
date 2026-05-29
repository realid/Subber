# 客户端持久队列设计

## 目标

客户端队列用于管理一批 Subber 任务的生命周期。它不是远端音频服务队列的替代品：

- 客户端队列负责文件级任务：添加、查看、暂停、恢复、失败记录、重试。
- 远端音频服务队列负责 GPU 任务：Demucs/Whisper 串行执行、远端排队位置、远端取消。

第一阶段先落地持久状态模型和查看命令，不立即 daemon 化，不改变现有 `run/transcribe/demucs/translate` 的执行路径。

## 分阶段落地

### 阶段 1：持久队列基础

新增 SQLite 状态库和最小管理命令：

```bash
subber queue add --task run --output-dir output input/*.mp4
subber queue list
subber queue status
subber queue watch --once
```

目标：

- 创建本地队列数据库。
- 添加 pending task。
- 展示队列列表和统计。
- 不启动听译、翻译或远端任务。

### 阶段 2：前台 runner

新增：

```bash
subber queue run
subber queue run --fail-fast
```

行为：

- 串行消费 pending task。
- 每个任务复用 Subber 工作流。
- 成功标记 `completed`。
- 失败标记 `failed`，默认继续处理下一个。
- 任务之间响应 pause/resume/stop-after-current。

### 阶段 3：workflow 事件化

将现有执行逻辑抽出到 `subber/workflow.py`，通过 callback 输出结构化事件：

```python
on_event({
    "stage": "remote_audio",
    "progress": 42,
    "message": "人声分离",
})
```

CLI UI 和 queue runner 都消费同一套 workflow 事件：

- CLI UI 负责打印。
- queue runner 负责写 SQLite。

### 阶段 4：daemon 化

新增：

```bash
subber daemon start
subber daemon stop
subber daemon status
subber daemon run
```

daemon 只负责消费 SQLite 队列。前台 UI 不直接执行任务，只读取状态库并展示。

当前实现：

- `subber daemon start` 拉起后台子进程，实际执行前台入口 `subber daemon run`。
- `subber daemon stop` 写入 `control.daemon_stop=true`，daemon 在任务边界退出。
- `subber daemon status` 读取 `daemon.json`、`daemon.lock` 和 heartbeat。
- `subber daemon run --once --dry-run` 可用于本地 smoke test。
- `subber daemon start --dry-run` 可用于本地验证，不调用远端服务。
- daemon 日志写入 `~/.local/state/subber/daemon.log`。

### 阶段 5：动态管理增强

新增：

```bash
subber queue retry TASK_ID
subber queue retry --failed
subber queue cancel-current
subber queue skip TASK_ID
subber queue remove TASK_ID
subber queue clear --completed
```

`cancel-current` 需要贯通本地子进程、远端 audio job DELETE 和翻译请求中断。第一版可以只在阶段边界响应。

当前队列管理规则：

- `queue retry TASK_ID` 只允许重置 `failed/interrupted/cancelled` 任务。
- `queue retry --failed` 批量重置 `failed/interrupted` 任务。
- `queue skip TASK_ID` 只允许跳过 `pending` 任务。
- `queue remove TASK_ID` 只允许删除 `completed/failed/cancelled/skipped/interrupted` 任务。
- `queue clear --completed` 批量删除 `completed` 任务。
- `queue cancel-current` 写入取消请求，runner 在 workflow 阶段边界将当前任务标记为 `cancelled`。
- `running` 任务不能通过 `remove` 删除。

## 状态库

默认路径：

```text
~/.local/state/subber/queue.db
```

可通过环境变量覆盖：

```bash
SUBBER_QUEUE_DB=/path/to/queue.db
```

### runs

一次批处理对应一个 run。

```sql
CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    command TEXT NOT NULL,
    status TEXT NOT NULL,
    options_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    updated_at REAL NOT NULL
);
```

`status`：

- `pending`: 已创建但未开始。
- `running`: runner 正在消费该 run。
- `paused`: 用户暂停。
- `completed`: 全部任务完成。
- `failed`: 存在失败且 runner 已结束。
- `stopped`: 用户要求停止。
- `interrupted`: runner/daemon 崩溃或被杀。

### tasks

一个输入文件对应一个 task。

```sql
CREATE TABLE tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    input_path TEXT NOT NULL,
    output_prefix TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT,
    progress INTEGER,
    error TEXT,
    remote_job_id TEXT,
    options_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    updated_at REAL NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(id)
);
```

`task_type`：

- `run`
- `demucs`
- `transcribe`
- `translate`

`status`：

- `pending`
- `translate_pending`
- `running`
- `paused`
- `completed`
- `failed`
- `cancelled`
- `skipped`
- `interrupted`

`stage`：

- `prepare_audio`
- `remote_audio`
- `transcribe`
- `translate`
- `done`

### events

记录任务状态变化和关键日志。不得写入密钥。

```sql
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    task_id INTEGER,
    level TEXT NOT NULL,
    event TEXT NOT NULL,
    message TEXT,
    payload_json TEXT,
    created_at REAL NOT NULL
);
```

### control

队列控制状态。runner/daemon 周期性读取。

```sql
CREATE TABLE control (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);
```

第一版控制键：

- `paused`: `true|false`
- `stop_after_current`: `true|false`
- `cancel_current`: `true|false`

## 命令设计

### 添加任务

```bash
subber queue add --task run --output-dir output input/A.mp4 input/B.mp4
subber queue add --task transcribe --demucs best --output-dir output input/*.avi
subber queue add --task translate output/*.ja.srt
```

添加时需要保存配置快照到 `options_json`，避免之后修改 `config.yaml` 影响已入队任务。

### 查看任务

```bash
subber queue list
subber queue status
subber queue watch
subber queue watch --once
subber queue watch --events 5
subber queue watch --all
subber queue watch --no-clear
subber queue watch --json
subber queue logs
subber queue logs --task TASK_ID
subber queue logs --follow
subber queue logs --verbose
subber queue logs --jsonl
```

`queue list` 输出示例：

```text
ID  State      Stage         Progress  Input
1   completed  done          100%      A.mp4
2   running    remote_audio  42%       B.mp4
3   pending    -             -         C.mp4
```

`queue status` 输出示例：

```text
Queue: default
pending: 3
running: 1
completed: 12
failed: 1
```

`queue watch` 是当前队列现场视图，默认清屏刷新，显示 summary、running task、任务列表和 running task 最近事件：

```text
Subber Queue  23:59:12

Summary  pending=2  running=1  completed=8  failed=0  cancelled=0  paused=false

Current
#12   running    remote_audio  42%      VICD-012.avi
      last remote_audio  人声分离中 progress=42

Queue
#12   running    remote_audio  42%      VICD-012.avi
#13   pending    -             -        XV-874.avi
#14   pending    -             -        EVO-058.avi
```

`queue watch --json` 输出同一份快照对象，供外部监控或未来 GUI 使用。

队列进度来源：

- daemon/queue runner 是任务 owner，负责调用远端音频服务。
- `remote_whisper_client.py --json-events` 将远端 SSE 状态转换成 JSONL workflow event。
- queue runner 解析 JSONL，写入 `tasks.stage`、`tasks.progress`、`tasks.remote_job_id` 和 `events`。
- `queue watch` 只读取 SQLite 快照，不直接访问远端音频服务。

### 跨任务流水线

queue runner 维护两个资源槽：

- `audio`: 执行 `demucs`、`transcribe`，以及 `run` 的音频处理与听译部分。
- `translate`: 执行 `translate`，以及 `run` 的字幕翻译部分。

`run` 任务输入视频/音频时不再一次性占用完整工作流。音频阶段成功后，任务状态变为 `translate_pending`，`stage=translate`，音频槽可以继续消费下一条任务；翻译槽会在可用时消费该任务生成 `*.zh.srt`。

示例：

```text
任务 A: running/transcribe      -> translate_pending/translate -> running/translate -> completed
任务 B: pending                -> running/prepare_audio       -> ...
```

默认资源并发：

- 同一时间最多 1 个 audio 阶段，避免多个 Whisper/Demucs 任务抢远端音频服务。
- 同一时间最多 1 个 translate 阶段，避免多个翻译任务抢同一个 LLM 服务。
- audio 和 translate 可以同时运行，因为它们通常对应不同服务器。

翻译失败重试时，如果失败阶段是 `translate`，任务会回到 `translate_pending`，复用已有 `*.ja.srt`。

`queue logs` 从 SQLite `events` 表读取结构化事件，相当于队列模式下的轻量 UI 日志：

```text
23:41:08 #3    prepare_audio INFO    prepare_audio    准备音频
23:41:08 #3    remote_audio  INFO    remote_audio     提交远端音频处理 input=A.mka
23:43:21 #3    transcribe    INFO    transcribe       远端听译完成 output=A.ja.srt
```

`queue logs` 默认不输出进度条、框线、spinner 或完整 JSON。需要完整 payload 时使用 `--verbose`；需要脚本消费时使用 `--jsonl`。

### 控制队列

```bash
subber queue pause
subber queue resume
subber queue stop-after-current
```

第一版控制只影响“是否继续取下一个任务”。运行中任务不强制中断。

## daemon 设计

daemon 是 queue runner 的后台形态。

职责：

- 单实例消费队列。
- 写 heartbeat。
- 响应 control。
- 将 `running` 且无活动进程的任务标记为 `interrupted`。

单实例锁：

```text
~/.local/state/subber/daemon.lock
```

daemon 状态：

```text
~/.local/state/subber/daemon.json
```

daemon 日志：

```text
~/.local/state/subber/daemon.log
```

示例：

```json
{
  "pid": 12345,
  "started_at": 1780000000.0,
  "heartbeat_at": 1780000010.0,
  "queue_db": "/Users/me/.local/state/subber/queue.db"
}
```

## 与远端队列的关系

客户端 task 进入 `remote_audio` 阶段后，远端音频服务可能继续排队。此时客户端 task 仍是 `running`，但 `stage` 和 event 中应记录远端状态：

```json
{
  "stage": "remote_audio",
  "remote_state": "queued",
  "remote_queue_position": 2,
  "remote_queue_size": 5,
  "remote_job_id": "abc"
}
```

客户端不因为远端排队而重提任务。重试只适用于：

- 上传连接失败。
- SSE 断开重连。
- 状态查询失败。
- 结果下载失败。

## 退出码

- `0`: 命令成功。
- `2`: 参数或配置错误。
- `3`: 队列运行存在任务失败，或 daemon/runner 运行时错误。

`queue add/list/status/watch` 成功时返回 `0`。`queue run` 如果有任务失败但未使用 `--fail-fast`，最终返回 `3`。

## 不做的事情

当前不做：

- 同类资源多 worker 并发。
- 优先级。
- 任务任意重排。
- Web UI。
- 跨机器队列同步。
- 运行中强制取消所有阶段。

这些能力需要等状态模型和 workflow 事件化稳定后再加。
