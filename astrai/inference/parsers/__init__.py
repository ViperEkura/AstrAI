"""Model output parsers for reasoning blocks and structured tool calls."""

from astrai.config.inference_config import DEFAULT_PARSER_CONFIG, ParserConfig
from astrai.inference.parsers.events import ParsedDelta, ToolCallDelta
from astrai.inference.parsers.pipeline import (
    REASONING_PARSERS,
    TOOL_PARSERS,
    OutputParser,
    list_reasoning_parsers,
    list_tool_parsers,
    register_reasoning_parser,
    register_tool_parser,
)
from astrai.inference.parsers.thinking import (
    ReasoningParser,
    ThinkTagParser,
    prompt_starts_in_thinking,
    resolve_token_id,
    split_thinking,
)
from astrai.inference.parsers.tool import JsonToolParser, ToolParser

__all__ = [
    "DEFAULT_PARSER_CONFIG",
    "JsonToolParser",
    "OutputParser",
    "ParsedDelta",
    "ParserConfig",
    "REASONING_PARSERS",
    "ReasoningParser",
    "TOOL_PARSERS",
    "ThinkTagParser",
    "ToolCallDelta",
    "ToolParser",
    "list_reasoning_parsers",
    "list_tool_parsers",
    "prompt_starts_in_thinking",
    "register_reasoning_parser",
    "register_tool_parser",
    "resolve_token_id",
    "split_thinking",
]
