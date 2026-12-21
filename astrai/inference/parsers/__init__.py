"""Model output parsers for reasoning blocks and structured tool calls."""

from astrai.config.inference_config import DEFAULT_PARSER_CONFIG, ParserConfig
from astrai.inference.parsers.base import (
    ParsedDelta,
    StreamParser,
    ToolCallDelta,
    resolve_parser_config,
    resolve_token_id,
    resolve_turn_start_token,
)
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
    ThinkTagParser,
    prompt_starts_in_thinking,
    split_thinking,
)
from astrai.inference.parsers.tool import JsonToolParser

__all__ = [
    "DEFAULT_PARSER_CONFIG",
    "JsonToolParser",
    "OutputParser",
    "ParsedDelta",
    "ParserConfig",
    "REASONING_PARSERS",
    "StreamParser",
    "TOOL_PARSERS",
    "ThinkTagParser",
    "ToolCallDelta",
    "list_reasoning_parsers",
    "list_tool_parsers",
    "prompt_starts_in_thinking",
    "register_reasoning_parser",
    "register_tool_parser",
    "resolve_parser_config",
    "resolve_token_id",
    "resolve_turn_start_token",
    "split_thinking",
]
