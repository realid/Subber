from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .config import Config


@dataclass(frozen=True)
class WorkflowTask:
    task_type: str
    input_path: str
    output_prefix: str
    dry_run: bool = False


@dataclass(frozen=True)
class WorkflowEvent:
    stage: str
    message: str = ""
    progress: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)


WorkflowCallback = Callable[[WorkflowEvent], None]


class WorkflowRunner(Protocol):
    def __call__(
        self,
        task: str,
        input_path: str,
        prefix: str,
        cfg: Config,
        *,
        dry_run: bool = False,
        on_event: WorkflowCallback | None = None,
    ) -> int:
        ...


def emit(
    callback: WorkflowCallback | None,
    stage: str,
    message: str = "",
    progress: int | None = None,
    **payload: Any,
) -> None:
    if callback is None:
        return
    callback(WorkflowEvent(stage=stage, message=message, progress=progress, payload=payload))


def run_task(
    task: WorkflowTask,
    cfg: Config,
    *,
    runner: WorkflowRunner,
    on_event: WorkflowCallback | None = None,
) -> int:
    return runner(
        task.task_type,
        task.input_path,
        task.output_prefix,
        cfg,
        dry_run=task.dry_run,
        on_event=on_event,
    )
