"""Shared output parser data contracts, base class, composite pipeline, and registry."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Type,
    runtime_checkable,
)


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


@runtime_checkable
class TokenIdLookup(Protocol):
    """Minimal tokenizer capability required to map a single token to its ID."""

    def token_to_id(self, token: str) -> Optional[int]: ...


def resolve_token_id(tokenizer: Optional[Any], token: str) -> Optional[int]:
    """Resolve a single token string to its integer ID via :class:`TokenIdLookup`."""
    if not token or not isinstance(tokenizer, TokenIdLookup):
        return None
    tid = tokenizer.token_to_id(token)
    return tid if type(tid) is int else None


def trailing_prefix_len(text: str, needle: str) -> int:
    """Return length of the longest suffix of *text* that is a strict prefix of *needle*."""
    if not text or len(needle) <= 1:
        return 0
    max_k = min(len(text), len(needle) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(needle[:k]):
            return k
    return 0


class StreamParser(ABC):
    """Unified interface for incremental and offline model output parsers."""

    def __init__(self, tokenizer: Optional[Any] = None) -> None:
        self.tokenizer = tokenizer

    @property
    def in_reasoning(self) -> bool:
        """True while the parser is currently inside a reasoning block."""
        return False

    @property
    def has_tool_calls(self) -> bool:
        """True if at least one tool call has been detected in the stream."""
        return False

    def is_reasoning_end(self, token_ids: Sequence[int]) -> bool:
        """Return True if *token_ids* contains the reasoning end token."""
        return False

    def prepare_from_prompt(self, prompt: str) -> None:
        """Optionally initialize parser state from the rendered *prompt*."""

    @abstractmethod
    def feed(
        self,
        text: str,
        delta_token_ids: Optional[Sequence[int]] = None,
    ) -> List[ParsedDelta]:
        """Consume an incremental text/token-ID chunk and emit parsed deltas."""

    @abstractmethod
    def finalize(self) -> List[ParsedDelta]:
        """Flush any buffered text once generation finishes."""

    @abstractmethod
    def parse_complete(self, text: str) -> ParsedDelta:
        """Parse complete model output without mutating streaming state."""


ParserType = Type[StreamParser]


class OutputParser(StreamParser):
    """Composite :class:`StreamParser` chaining ordered parsing stages.

    Each stage receives the previous stage's ``delta.content`` while
    ``reasoning`` and ``tool_calls`` pass straight through.
    """

    def __init__(
        self,
        stages: Sequence[StreamParser] = (),
        *,
        tokenizer: Optional[Any] = None,
    ) -> None:
        super().__init__(tokenizer)
        self.stages: Tuple[StreamParser, ...] = tuple(stages)

    @property
    def in_reasoning(self) -> bool:
        return any(stage.in_reasoning for stage in self.stages)

    @property
    def has_tool_calls(self) -> bool:
        return any(stage.has_tool_calls for stage in self.stages)

    def is_reasoning_end(self, token_ids: Sequence[int]) -> bool:
        return any(stage.is_reasoning_end(token_ids) for stage in self.stages)

    def prepare_from_prompt(self, prompt: str) -> None:
        for stage in self.stages:
            stage.prepare_from_prompt(prompt)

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


class ParserManager:
    """Registry and factory for reasoning and tool-call parsers (vLLM style)."""

    reasoning_parsers: Dict[str, ParserType] = {}
    tool_parsers: Dict[str, ParserType] = {}

    @classmethod
    def register_reasoning(cls, name: str) -> Callable[[ParserType], ParserType]:
        """Decorator registering a reasoning parser class under *name*."""

        def decorator(parser_cls: ParserType) -> ParserType:
            cls.reasoning_parsers[name] = parser_cls
            return parser_cls

        return decorator

    @classmethod
    def register_tool(cls, name: str) -> Callable[[ParserType], ParserType]:
        """Decorator registering a tool parser class under *name*."""

        def decorator(parser_cls: ParserType) -> ParserType:
            cls.tool_parsers[name] = parser_cls
            return parser_cls

        return decorator

    @classmethod
    def list_reasoning_parsers(cls) -> Tuple[str, ...]:
        return tuple(sorted(cls.reasoning_parsers))

    @classmethod
    def list_tool_parsers(cls) -> Tuple[str, ...]:
        return tuple(sorted(cls.tool_parsers))

    @classmethod
    def get_reasoning_parser(cls, name: str) -> ParserType:
        if name not in cls.reasoning_parsers:
            raise ValueError(
                f"Unknown reasoning parser {name!r}; "
                f"registered: {cls.list_reasoning_parsers()}"
            )
        return cls.reasoning_parsers[name]

    @classmethod
    def get_tool_parser(cls, name: str) -> ParserType:
        if name not in cls.tool_parsers:
            raise ValueError(
                f"Unknown tool parser {name!r}; registered: {cls.list_tool_parsers()}"
            )
        return cls.tool_parsers[name]

    @classmethod
    def normalize_name(cls, name: Optional[str]) -> Optional[str]:
        if name is None or name == "" or name == "none":
            return None
        return name

    @classmethod
    def validate_names(
        cls,
        *,
        reasoning_parser: Optional[str] = None,
        tool_call_parser: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        rp = cls.normalize_name(reasoning_parser)
        tp = cls.normalize_name(tool_call_parser)
        if rp is not None:
            cls.get_reasoning_parser(rp)
        if tp is not None:
            cls.get_tool_parser(tp)
        return rp, tp

    @classmethod
    def create_pipeline(
        cls,
        tokenizer: Optional[Any] = None,
        *,
        reasoning_parser: Optional[str] = None,
        tool_call_parser: Optional[str] = None,
        prompt: Optional[str] = None,
        starts_in_thinking: bool = False,
    ) -> OutputParser:
        """Build an :class:`OutputParser` pipeline from parser names and *tokenizer*."""
        rp_name, tp_name = cls.validate_names(
            reasoning_parser=reasoning_parser,
            tool_call_parser=tool_call_parser,
        )
        stages: List[StreamParser] = []
        if rp_name is not None:
            rp_cls = cls.get_reasoning_parser(rp_name)
            stage = (
                rp_cls(tokenizer, starts_in_thinking=True)
                if starts_in_thinking
                else rp_cls(tokenizer)
            )
            if prompt is not None and not starts_in_thinking:
                stage.prepare_from_prompt(prompt)
            stages.append(stage)
        if tp_name is not None:
            tp_cls = cls.get_tool_parser(tp_name)
            stages.append(tp_cls(tokenizer))
        return OutputParser(stages, tokenizer=tokenizer)
