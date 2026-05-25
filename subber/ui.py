from __future__ import annotations

import os
import shutil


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
