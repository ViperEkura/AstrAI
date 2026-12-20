"""Protocol-neutral output parsing deltas and completed message structures."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ToolCallDelta:
    """One tool-call delta (streaming) or completed call (offline)."""

    index: int
    id: Optional[str] = None
    name: Optional[str] = None
    arguments: str = ""


@dataclass(frozen=True)
class ParsedDelta:
    """Protocol-neutral output chunk (streaming delta or complete message)."""

    reasoning: str = ""
    content: str = ""
    tool_calls: Tuple[ToolCallDelta, ...] = ()
