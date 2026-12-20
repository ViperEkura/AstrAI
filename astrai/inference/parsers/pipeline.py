"""Facade and lightweight registries composing reasoning and tool-call parsers."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from astrai.config.inference_config import DEFAULT_PARSER_CONFIG, ParserConfig
from astrai.inference.parsers.events import ParsedDelta
from astrai.inference.parsers.thinking import ReasoningParser, ThinkTagParser
from astrai.inference.parsers.tool import JsonToolParser, ToolParser

ReasoningFactory = Callable[..., ReasoningParser]
ToolFactory = Callable[..., ToolParser]

REASONING_PARSERS: Dict[str, ReasoningFactory] = {}
TOOL_PARSERS: Dict[str, ToolFactory] = {}


def register_reasoning_parser(
    name: str,
) -> Callable[[ReasoningFactory], ReasoningFactory]:
    """Register a reasoning parser factory under *name*."""

    def decorator(factory: ReasoningFactory) -> ReasoningFactory:
        REASONING_PARSERS[name] = factory
        return factory

    return decorator


def register_tool_parser(name: str) -> Callable[[ToolFactory], ToolFactory]:
    """Register a tool parser factory under *name*."""

    def decorator(factory: ToolFactory) -> ToolFactory:
        TOOL_PARSERS[name] = factory
        return factory

    return decorator


def list_reasoning_parsers() -> Tuple[str, ...]:
    """Return registered reasoning parser names in sorted order."""
    return tuple(sorted(REASONING_PARSERS))


def list_tool_parsers() -> Tuple[str, ...]:
    """Return registered tool parser names in sorted order."""
    return tuple(sorted(TOOL_PARSERS))


register_reasoning_parser("think")(ThinkTagParser)
register_tool_parser("json")(
    lambda config=None, **kwargs: JsonToolParser(
        config=config, allow_bare_json=None, **kwargs
    )
)
register_tool_parser("hermes")(
    lambda config=None, **kwargs: JsonToolParser(
        config=config, allow_bare_json=False, **kwargs
    )
)


class OutputParser:
    """Protocol-neutral streaming and offline output parser pipeline.

    Composes an optional :class:`ReasoningParser` followed by an optional
    :class:`ToolParser`. Setting a parser name to ``None`` or ``"none"`` in
    :class:`ParserConfig` bypasses that stage with zero overhead.
    """

    def __init__(
        self,
        *,
        reasoning: Optional[ReasoningParser] = None,
        tool: Optional[ToolParser] = None,
    ) -> None:
        self._reasoning = reasoning
        self._tool = tool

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

        rp: Optional[ReasoningParser] = None
        if cfg.reasoning_parser is not None and cfg.reasoning_parser != "none":
            if cfg.reasoning_parser not in REASONING_PARSERS:
                raise ValueError(
                    f"Unknown reasoning parser {cfg.reasoning_parser!r}; "
                    f"registered: {list_reasoning_parsers()}"
                )
            rp = REASONING_PARSERS[cfg.reasoning_parser](
                config=cfg,
                tokenizer=tokenizer,
                starts_in_thinking=starts_in_thinking,
            )

        tp: Optional[ToolParser] = None
        if enable_tools and cfg.tool_parser is not None and cfg.tool_parser != "none":
            if cfg.tool_parser not in TOOL_PARSERS:
                raise ValueError(
                    f"Unknown tool parser {cfg.tool_parser!r}; "
                    f"registered: {list_tool_parsers()}"
                )
            tp = TOOL_PARSERS[cfg.tool_parser](
                config=cfg,
                tokenizer=tokenizer,
            )

        return cls(reasoning=rp, tool=tp)

    @property
    def in_reasoning(self) -> bool:
        return self._reasoning is not None and self._reasoning.in_reasoning

    @property
    def has_tool_calls(self) -> bool:
        return self._tool is not None and self._tool.has_tool_calls

    def feed(
        self,
        text: str,
        delta_token_ids: Optional[Sequence[int]] = None,
    ) -> List[ParsedDelta]:
        if self._reasoning is None:
            if self._tool is None:
                return [ParsedDelta(content=text)] if text else []
            return self._tool.feed(text, delta_token_ids=delta_token_ids)

        r_deltas = self._reasoning.feed(text, delta_token_ids=delta_token_ids)
        if self._tool is None:
            return r_deltas

        if (
            not r_deltas
            and not text
            and delta_token_ids
            and not self._reasoning.in_reasoning
        ):
            return self._tool.feed("", delta_token_ids=delta_token_ids)

        out: List[ParsedDelta] = []
        for delta in r_deltas:
            if delta.reasoning:
                out.append(ParsedDelta(reasoning=delta.reasoning))
            if delta.content:
                out.extend(self._tool.feed(delta.content))
        return out

    def finalize(self) -> List[ParsedDelta]:
        out: List[ParsedDelta] = []
        if self._reasoning is not None:
            for delta in self._reasoning.finalize():
                if delta.reasoning:
                    out.append(ParsedDelta(reasoning=delta.reasoning))
                if delta.content:
                    if self._tool is not None:
                        out.extend(self._tool.feed(delta.content))
                    else:
                        out.append(ParsedDelta(content=delta.content))
        if self._tool is not None:
            out.extend(self._tool.finalize())
        return out

    def parse_complete(self, text: str) -> ParsedDelta:
        if self._reasoning is not None:
            reasoning, body = self._reasoning.parse_complete(text)
        else:
            reasoning, body = "", text

        if self._tool is not None:
            content, tool_calls = self._tool.parse_complete(body)
        else:
            content, tool_calls = body, ()

        return ParsedDelta(
            reasoning=reasoning,
            content=content,
            tool_calls=tool_calls,
        )
