"""Composite output parser pipeline and lightweight parser registries."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from astrai.config.inference_config import DEFAULT_PARSER_CONFIG, ParserConfig
from astrai.inference.parsers.base import (
    ParsedDelta,
    StreamParser,
    ToolCallDelta,
    resolve_token_id,
)
from astrai.inference.parsers.thinking import ThinkTagParser
from astrai.inference.parsers.tool import JsonToolParser

ParserFactory = Callable[..., StreamParser]

REASONING_PARSERS: Dict[str, ParserFactory] = {}
TOOL_PARSERS: Dict[str, ParserFactory] = {}


def register_reasoning_parser(
    name: str,
) -> Callable[[ParserFactory], ParserFactory]:
    """Register a reasoning parser factory under *name*."""

    def decorator(factory: ParserFactory) -> ParserFactory:
        REASONING_PARSERS[name] = factory
        return factory

    return decorator


def register_tool_parser(name: str) -> Callable[[ParserFactory], ParserFactory]:
    """Register a tool parser factory under *name*."""

    def decorator(factory: ParserFactory) -> ParserFactory:
        TOOL_PARSERS[name] = factory
        return factory

    return decorator


def list_reasoning_parsers() -> Tuple[str, ...]:
    """Return registered reasoning parser names in sorted order."""
    return tuple(sorted(REASONING_PARSERS))


def list_tool_parsers() -> Tuple[str, ...]:
    """Return registered tool parser names in sorted order."""
    return tuple(sorted(TOOL_PARSERS))


def _build_think_parser(
    *,
    config: ParserConfig,
    tokenizer: Optional[Any] = None,
    starts_in_thinking: bool = False,
) -> ThinkTagParser:
    return ThinkTagParser(
        open_tag=config.think_start_token,
        close_tag=config.think_end_token,
        open_id=resolve_token_id(tokenizer, config.think_start_token),
        close_id=resolve_token_id(tokenizer, config.think_end_token),
        starts_in_thinking=starts_in_thinking,
    )


def _build_json_tool_parser(
    *,
    config: ParserConfig,
    tokenizer: Optional[Any] = None,
    allow_bare_json: Optional[bool] = None,
) -> JsonToolParser:
    return JsonToolParser(
        open_tag=config.tool_call_start_token,
        close_tag=config.tool_call_end_token,
        open_id=resolve_token_id(tokenizer, config.tool_call_start_token),
        close_id=resolve_token_id(tokenizer, config.tool_call_end_token),
        allow_bare_json=(
            config.allow_bare_json if allow_bare_json is None else allow_bare_json
        ),
    )


register_reasoning_parser("think")(_build_think_parser)
register_tool_parser("json")(_build_json_tool_parser)
register_tool_parser("hermes")(
    lambda **kwargs: _build_json_tool_parser(allow_bare_json=False, **kwargs)
)


class OutputParser(StreamParser):
    """Composite :class:`StreamParser` chaining ordered parsing stages.

    Each stage receives the previous stage's ``delta.content`` while
    ``reasoning`` and ``tool_calls`` pass straight through.
    """

    def __init__(self, stages: Sequence[StreamParser] = ()) -> None:
        self.stages: Tuple[StreamParser, ...] = tuple(stages)

    @classmethod
    def from_config(
        cls,
        config: Optional[ParserConfig] = None,
        *,
        tokenizer: Optional[Any] = None,
        starts_in_thinking: bool = False,
        enable_tools: bool = True,
    ) -> "OutputParser":
        """Build a pipeline from :class:`ParserConfig` and optional *tokenizer*."""
        cfg = config if config is not None else DEFAULT_PARSER_CONFIG
        stages: List[StreamParser] = []

        if cfg.reasoning_parser is not None and cfg.reasoning_parser != "none":
            if cfg.reasoning_parser not in REASONING_PARSERS:
                raise ValueError(
                    f"Unknown reasoning parser {cfg.reasoning_parser!r}; "
                    f"registered: {list_reasoning_parsers()}"
                )
            stages.append(
                REASONING_PARSERS[cfg.reasoning_parser](
                    config=cfg,
                    tokenizer=tokenizer,
                    starts_in_thinking=starts_in_thinking,
                )
            )

        if enable_tools and cfg.tool_parser is not None and cfg.tool_parser != "none":
            if cfg.tool_parser not in TOOL_PARSERS:
                raise ValueError(
                    f"Unknown tool parser {cfg.tool_parser!r}; "
                    f"registered: {list_tool_parsers()}"
                )
            stages.append(
                TOOL_PARSERS[cfg.tool_parser](
                    config=cfg,
                    tokenizer=tokenizer,
                )
            )

        return cls(stages)

    @property
    def in_reasoning(self) -> bool:
        return any(stage.in_reasoning for stage in self.stages)

    @property
    def has_tool_calls(self) -> bool:
        return any(stage.has_tool_calls for stage in self.stages)

    def feed(
        self,
        text: str,
        delta_token_ids: Optional[Sequence[int]] = None,
    ) -> List[ParsedDelta]:
        if not self.stages:
            return [ParsedDelta(content=text)] if text else []

        deltas = self.stages[0].feed(text, delta_token_ids=delta_token_ids)
        for idx, stage in enumerate(self.stages[1:], start=1):
            prev = self.stages[idx - 1]
            if not deltas and not text and delta_token_ids and not prev.in_reasoning:
                deltas = stage.feed("", delta_token_ids=delta_token_ids)
                continue
            next_deltas: List[ParsedDelta] = []
            for delta in deltas:
                if delta.reasoning or delta.tool_calls:
                    next_deltas.append(
                        ParsedDelta(
                            reasoning=delta.reasoning,
                            tool_calls=delta.tool_calls,
                        )
                    )
                if delta.content:
                    next_deltas.extend(stage.feed(delta.content))
            deltas = next_deltas
        return deltas

    def finalize(self) -> List[ParsedDelta]:
        if not self.stages:
            return []

        deltas = self.stages[0].finalize()
        for stage in self.stages[1:]:
            next_deltas: List[ParsedDelta] = []
            for delta in deltas:
                if delta.reasoning or delta.tool_calls:
                    next_deltas.append(
                        ParsedDelta(
                            reasoning=delta.reasoning,
                            tool_calls=delta.tool_calls,
                        )
                    )
                if delta.content:
                    next_deltas.extend(stage.feed(delta.content))
            next_deltas.extend(stage.finalize())
            deltas = next_deltas
        return deltas

    def parse_complete(self, text: str) -> ParsedDelta:
        reasoning_parts: List[str] = []
        tool_calls: List[ToolCallDelta] = []
        body = text
        for stage in self.stages:
            parsed = stage.parse_complete(body)
            if parsed.reasoning:
                reasoning_parts.append(parsed.reasoning)
            if parsed.tool_calls:
                tool_calls.extend(parsed.tool_calls)
            body = parsed.content
        return ParsedDelta(
            reasoning="".join(reasoning_parts),
            content=body,
            tool_calls=tuple(tool_calls),
        )
