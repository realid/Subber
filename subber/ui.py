from __future__ import annotations

import os
import re
import shutil
import sys

try:
    from rich.box import ROUNDED
    from rich.console import Console
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.table import Table
except ImportError:
    Console = None
    Panel = None
    Rule = None
    ROUNDED = None
    Table = None


def ui_width(default: int = 110) -> int:
    max_width = default
    raw = os.getenv("SUBBER_UI_MAX_WIDTH")
    if raw:
        try:
            max_width = max(40, int(raw))
        except ValueError:
            max_width = default
    columns = shutil.get_terminal_size((max_width, 24)).columns
    return max(40, min(columns, max_width))


class TerminalUI:
    def __init__(self, *, version: str, enabled: bool | None = None) -> None:
        use_rich = Console is not None and (sys.stderr.isatty() if enabled is None else enabled)
        self.console = Console(width=ui_width()) if use_rich and Console is not None else None
        self.version = version
        self.step_index = 0

    def print(self, markup: str, *, style: str | None = None) -> None:
        if self.console is not None:
            self.console.print(markup, style=style)
            return
        plain = re.sub(r"\[/?[A-Za-z][^\]]*\]", "", markup)
        print(plain, flush=True)

    def banner(self) -> None:
        if self.console is not None and Panel is not None:
            title = f"[bold]Subber[/bold] [dim]{self.version}[/dim]"
            subtitle = "[dim]多语种视频听译 → 中文字幕[/dim]"
            self.console.print(Panel(f"{title}\n{subtitle}", box=ROUNDED))
        else:
            w = ui_width() - 2
            print(f"╭{'─' * w}╮")
            print(f"│ Subber {self.version}{' ' * (w - 8 - len(self.version))}│")
            print(f"│ 多语种视频听译 → 中文字幕{' ' * (w - 13)}│")
            print(f"╰{'─' * w}╯")
        print()

    def step(self, msg: str, *, number: int | None = None) -> None:
        if number is None:
            self.step_index += 1
            number = self.step_index
        else:
            self.step_index = max(self.step_index, number)
        if self.console is not None and Rule is not None:
            self.console.print(Rule(f"[bold blue]{number}. {msg}[/bold blue]"))
        else:
            print()
            self.print(f"[bold blue][{number}] {msg}[/bold blue]")

    def step_done(self, elapsed: float | None = None) -> None:
        if elapsed is None:
            return
        m, s = divmod(int(elapsed), 60)
        if m:
            self.print(f"[dim]  ↳ {m}分{s}秒[/dim]")
        else:
            self.print(f"[dim]  ↳ {s}秒[/dim]")

    def summary_table(self, rows: list[tuple[str, str]]) -> None:
        if self.console is not None and Table is not None:
            table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
            table.add_column(style="dim", justify="right")
            table.add_column(style="")
            for key, val in rows:
                table.add_row(key, val)
            self.console.print(table)
        else:
            for key, val in rows:
                print(f"  {key}: {val}")

    def info(self, msg: str) -> None:
        self.print(f"[dim]{msg}[/dim]")

    def ok(self, msg: str) -> None:
        self.print(f"[green]✓ {msg}[/green]")

    def warn(self, msg: str) -> None:
        self.print(f"[yellow]⚠ {msg}[/yellow]")

    def fail(self, msg: str) -> None:
        self.print(f"[red]✗ {msg}[/red]")


def format_duration(seconds: float) -> str:
    total = int(seconds)
    h, r = divmod(total, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}时{m}分{s}秒"
    if m:
        return f"{m}分{s}秒"
    return f"{s}秒"
