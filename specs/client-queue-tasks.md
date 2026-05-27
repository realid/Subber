# 客户端持久队列任务卡

> 目标：把 `specs/client-queue.md` 拆成可逐步落地、可验证、可提交的小任务。每张任务卡都应能独立验收，避免一次性大改 CLI、workflow 和 daemon。

## 里程碑

- M1：持久队列状态模型可用，不执行任务。
- M2：CLI 可以添加、查看、监控队列。
- M3：前台 runner 可以串行消费队列。
- M4：workflow 输出结构化事件，CLI 和队列 runner 共用执行层。
- M5：daemon 消费队列，前台 UI 只读状态。
- M6：动态管理增强：retry、skip、remove、cancel-current。

## M1：持久队列状态模型

### Q-001：新增队列设计文档

状态：done

目标：

- 建立客户端持久队列的设计边界、schema、命令和 daemon 路线。

范围：

- 新增 `specs/client-queue.md`。

验收命令：

```bash
git diff --check -- specs/client-queue.md
```

预期：

- 命令退出码 `0`。
- 文档覆盖状态库、命令设计、daemon 设计、远端队列关系和退出码。

### Q-002：新增 SQLite 队列存储模块

状态：done

目标：

- 提供本地持久队列的基础读写能力。

范围：

- 新增 `subber/queue_store.py`。
- 使用 Python 标准库 `sqlite3`，不引入新依赖。
- 默认数据库路径：

```text
~/.local/state/subber/queue.db
```

- 支持环境变量覆盖：

```bash
SUBBER_QUEUE_DB=/path/to/queue.db
```

需要实现：

- `init_db(path=None)`
- `create_run(command, options)`
- `add_task(run_id, task_type, input_path, output_prefix, options)`
- `list_tasks(run_id=None, status=None)`
- `update_task(task_id, **fields)`
- `append_event(run_id=None, task_id=None, level="info", event="", message="", payload=None)`
- `get_control(key, default=None)`
- `set_control(key, value)`

不做：

- 不执行任务。
- 不做 daemon。
- 不做复杂迁移系统；第一版只需要 `schema_version`。

验收命令：

```bash
.venv/bin/python -m py_compile subber/queue_store.py
.venv/bin/python -m unittest tests.test_queue_store
```

预期：

- 编译退出码 `0`。
- 单测覆盖建库、添加 run/task、状态更新、event 写入、control 读写。

依赖：

- Q-001

### Q-003：新增队列存储测试

状态：done

目标：

- 为 Q-002 建立最小回归测试。

范围：

- 新增 `tests/test_queue_store.py`。

测试用例：

- 使用临时目录创建 SQLite。
- 初始化 schema。
- 创建 run。
- 添加两个 task。
- 查询 pending task。
- 将 task 标记为 running/completed。
- 写入 event。
- 写入并读取 `paused` control。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_queue_store
```

预期：

- 测试退出码 `0`。

依赖：

- Q-002

## M2：CLI 队列管理命令

### Q-010：增加 `subber queue` 命令骨架

状态：done

目标：

- 在 CLI 中增加 `queue` 子命令组。

范围：

- 修改 `subber/cli.py`。
- 只接入命令解析和帮助，不执行真实工作流。

命令：

```bash
subber queue add --task run INPUT...
subber queue list
subber queue status
subber queue watch --once
```

不做：

- 不实现 `queue run`。
- 不启动 daemon。

验收命令：

```bash
.venv/bin/python -m subber.cli queue --help
.venv/bin/python -m subber.cli queue add --help
.venv/bin/python -m unittest tests.test_cli
```

预期：

- help 能列出 `add/list/status/watch`。
- 现有 CLI 测试通过。

依赖：

- Q-002

### Q-011：实现 `queue add`

状态：done

目标：

- 将输入文件添加为 pending task。

范围：

- 修改 `subber/cli.py`。
- 调用 `subber/queue_store.py`。

行为：

- `--task` 支持 `run|demucs|transcribe|translate`。
- 支持 `--output-dir DIR`。
- 多输入时禁止 `--output-prefix`。
- 写入配置快照到 `options_json`。
- 不启动任务。

示例：

```bash
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue add --task run --output-dir output input/A.mp4 input/B.mp4
```

验收命令：

```bash
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue add --task run --output-dir output input/A.mp4 input/B.mp4
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue list
```

预期：

- `queue add` 退出码 `0`。
- `queue list` 显示两个 pending task。

依赖：

- Q-010

### Q-012：实现 `queue list/status/watch --once`

状态：done

目标：

- 提供队列可观测性。

范围：

- 修改 `subber/cli.py`。
- 可选新增 `subber/queue_ui.py`，负责格式化展示。

输出示例：

```text
ID  State      Stage         Input
1   pending    -             input/A.mp4
2   pending    -             input/B.mp4
```

`queue status` 示例：

```text
pending: 2
running: 0
completed: 0
failed: 0
```

验收命令：

```bash
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue list
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue status
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue watch --once
```

预期：

- 三个命令退出码 `0`。
- 输出包含 pending task 和统计。

依赖：

- Q-011

### Q-013：实现队列控制命令

状态：done

目标：

- 让后续 runner/daemon 能响应用户控制。

范围：

- 修改 `subber/cli.py`。
- 写入 `control` 表。

命令：

```bash
subber queue pause
subber queue resume
subber queue stop-after-current
```

行为：

- `pause` 设置 `paused=true`。
- `resume` 设置 `paused=false`。
- `stop-after-current` 设置 `stop_after_current=true`。

验收命令：

```bash
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue pause
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue status
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue resume
```

预期：

- `queue status` 能显示 paused/control 状态。

依赖：

- Q-012

## M3：前台队列 runner

### Q-020：实现 `queue run` 前台消费

状态：done

目标：

- 串行消费 pending task。

范围：

- 修改 `subber/cli.py`。
- 可选新增 `subber/queue_runner.py`。
- 第一版允许复用现有 `run_one()`，但必须更新 task 状态。

行为：

- 取第一个 pending task。
- 标记 `running`。
- 执行现有工作流。
- 成功标记 `completed`。
- 失败标记 `failed`，记录 error。
- 默认继续后续任务。
- `--fail-fast` 遇到失败后停止并返回 `3`。

验收命令：

```bash
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue run --dry-run
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue status
```

预期：

- dry-run 不调用远端服务。
- pending task 被消费并记录状态。

依赖：

- Q-011
- Q-012

### Q-021：runner 响应 pause/resume/stop-after-current

状态：done

目标：

- 支持基本动态管理。

范围：

- 修改 `subber/queue_runner.py` 或 `subber/cli.py`。

行为：

- `paused=true` 时不取下一个 pending task。
- `stop_after_current=true` 时当前 task 结束后退出 runner。
- 第一版不强制中断 running task。

验收命令：

```bash
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue pause
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue run --dry-run
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue resume
```

预期：

- pause 后 runner 不消费新任务。
- resume 后 runner 可继续。

依赖：

- Q-013
- Q-020

### Q-022：崩溃恢复标记

状态：done

目标：

- runner 启动时处理历史 running 任务。

范围：

- 修改 `subber/queue_runner.py`。

行为：

- runner 启动时将旧的 `running` task 标记为 `interrupted`。
- 追加 event。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_queue_runner
```

预期：

- 旧 running task 被标记 interrupted。

依赖：

- Q-020

## M4：workflow 事件化

### Q-030：抽离 `subber/workflow.py`

状态：done

目标：

- 将现有 `run_one()` 的核心执行变成可复用 workflow。

范围：

- 新增 `subber/workflow.py`。
- `subber/cli.py` 改为调用 workflow。

接口草案：

```python
def run_task(task: WorkflowTask, *, on_event: Callable[[WorkflowEvent], None]) -> int:
    ...
```

不做：

- 不改变用户命令行为。
- 不改变远端协议。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_cli tests.test_audio tests.test_remote_whisper_client
.venv/bin/python -m subber.cli transcribe --dry-run --demucs off --output-prefix /private/tmp/workflow_probe /private/tmp/subber_cli_probe.wav
```

预期：

- 原 dry-run 行为保持。
- 现有测试通过。

依赖：

- Q-020

### Q-031：queue runner 消费 workflow 事件

状态：done

目标：

- task 状态从粗粒度变成结构化更新。

范围：

- 修改 `subber/cli.py` 的前台 queue runner。
- 新增 `subber/workflow.py` 事件结构。

行为：

- `prepare_audio`、`remote_audio`、`transcribe`、`translate` 写入 `tasks.stage`。
- progress 写入 `tasks.progress`。
- 关键事件写入 `events`。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_cli tests.test_queue_store
```

预期：

- workflow event 能更新 task stage/progress。

依赖：

- Q-030

## M5：daemon 化

### Q-040：新增 daemon 命令骨架

状态：done

目标：

- 提供后台队列入口。

范围：

- 修改 `subber/cli.py`。
- 可选新增 `subber/daemon.py`。

命令：

```bash
subber daemon start
subber daemon stop
subber daemon status
```

验收命令：

```bash
.venv/bin/python -m subber.cli daemon --help
.venv/bin/python -m subber.cli daemon status
```

预期：

- 命令可用。
- 未启动时 status 明确显示 stopped。

依赖：

- Q-020

### Q-041：实现单实例锁和 heartbeat

状态：done

目标：

- 防止多个 daemon 同时消费同一队列。

范围：

- 新增 lock file。
- 新增 `daemon.json`。

路径：

```text
~/.local/state/subber/daemon.lock
~/.local/state/subber/daemon.json
```

验收命令：

```bash
.venv/bin/python -m unittest tests.test_daemon
```

预期：

- 重复启动被拒绝。
- heartbeat 可读取。

依赖：

- Q-040

### Q-042：daemon 消费队列

状态：done

目标：

- daemon 后台运行 queue runner。

范围：

- 修改 `subber/daemon.py`。

行为：

- start 后在后台消费 pending task。
- stop 设置控制状态并终止 daemon loop。
- status 显示 pid、heartbeat、当前 task。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_daemon
```

预期：

- daemon 可启动、查询、停止。
- 不启动多个实例。

依赖：

- Q-041

## M6：动态管理增强

### Q-050：实现 retry

状态：done

目标：

- 支持重跑失败任务。

命令：

```bash
subber queue retry TASK_ID
subber queue retry --failed
```

行为：

- `failed/interrupted/cancelled` 可重置为 `pending`。
- 清理 error、progress、stage。
- 追加 retry event。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_cli tests.test_queue_store
```

依赖：

- Q-020

### Q-051：实现 skip/remove/clear

状态：done

目标：

- 支持清理和跳过队列任务。

命令：

```bash
subber queue skip TASK_ID
subber queue remove TASK_ID
subber queue clear --completed
```

行为：

- pending task 可 skip。
- completed/failed/cancelled/skipped 可 remove。
- running task 不允许 remove。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_cli tests.test_queue_store
```

依赖：

- Q-012

### Q-052：实现 cancel-current

状态：done

目标：

- 尽力取消当前 running task。

范围：

- control 写入 `cancel_current=true`。
- runner 阶段边界检查。
- 后续与 workflow 事件化配合取消远端 job。

第一版行为：

- 如果尚未提交远端 job，直接标记 `cancelled`。
- 如果已提交远端 job，记录 `cancel_requested`，阶段边界处理。

验收命令：

```bash
.venv/bin/python -m unittest tests.test_cli tests.test_queue_store
```

依赖：

- Q-031

## 推荐执行顺序

第一批：

1. Q-002
2. Q-003
3. Q-010
4. Q-011
5. Q-012

第二批：

1. Q-013
2. Q-020
3. Q-021
4. Q-022

第三批：

1. Q-030
2. Q-031

第四批：

1. Q-040
2. Q-041
3. Q-042

第五批：

1. Q-050
2. Q-051
3. Q-052

## 总体验收

第一阶段完成后的验收：

```bash
.venv/bin/python -m unittest tests.test_queue_store tests.test_cli
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue add --task run --output-dir output input/A.mp4 input/B.mp4
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue list
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue status
SUBBER_QUEUE_DB=/tmp/subber-queue.db .venv/bin/python -m subber.cli queue watch --once
```

预期：

- 队列数据库创建成功。
- 两个 task 进入 `pending`。
- list/status/watch 输出稳定。
- 不调用 ffmpeg、远端音频服务或翻译服务。
