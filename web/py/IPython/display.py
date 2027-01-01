from __future__ import annotations

import itertools
from typing import Any

from workbench_runner.events import emit

_ids = itertools.count(1)


class DisplayHandle:
    def __init__(self) -> None:
        self.display_id = f"d{next(_ids)}"

    def update(self, data: dict[str, Any], raw: bool = True) -> None:
        emit({"type": "display", "display_id": self.display_id, "update": True, "data": data})


def display(data: Any, raw: bool = False, display_id: bool = False) -> DisplayHandle | None:
    if not raw:
        print(data if isinstance(data, str) else repr(data))
        return None
    handle = DisplayHandle()
    emit({"type": "display", "display_id": handle.display_id, "update": False, "data": data})
    return handle if display_id else None
