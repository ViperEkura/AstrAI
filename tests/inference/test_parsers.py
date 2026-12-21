"""Tests for config-driven streaming and offline output parsers."""

import json
import time
from typing import Dict, List, Optional, Sequence, Tuple

import pytest

from astrai.inference.parsers import (
    REASONING_PARSERS,
    TOOL_PARSERS,
    JsonToolParser,
    OutputParser,
    ParsedDelta,
    ParserConfig,
    StreamParser,
    ThinkTagParser,
    list_reasoning_parsers,
    list_tool_parsers,
    prompt_starts_in_thinking,
    register_reasoning_parser,
    register_tool_parser,
    split_thinking,
)
from astrai.inference.server.openai import OpenAIResponseBuilder
from astrai.inference.server.sse import GenContext, StopInfo
from tests.support.tokenizers import build_test_tokenizer


def _collect_thinking(
    pieces: Sequence[str],
    *,
    starts_in_thinking: bool = False,
    config: Optional[ParserConfig] = None,
) -> Tuple[str, str]:
    parser = ThinkTagParser(
        open_tag=config.think_start_token if config is not None else "<think>",
        close_tag=config.think_end_token if config is not None else "</think>",
        starts_in_thinking=starts_in_thinking,
    )
    rc: List[str] = []
    body: List[str] = []
    for piece in pieces:
        for delta in parser.feed(piece):
            if delta.reasoning:
                rc.append(delta.reasoning)
            if delta.content:
                body.append(delta.content)
    for delta in parser.finalize():
        if delta.reasoning:
            rc.append(delta.reasoning)
        if delta.content:
            body.append(delta.content)
    return "".join(rc), "".join(body)


def _simulate_tool_streaming(
    parser: StreamParser, text: str, *, chunk_size: int = 1
) -> Tuple[str, Dict[int, Dict[str, str]]]:
    content: List[str] = []
    calls: Dict[int, Dict[str, str]] = {}

    def _consume(deltas: List[ParsedDelta]) -> None:
        for delta in deltas:
            if delta.content:
                content.append(delta.content)
            for tc in delta.tool_calls:
                entry = calls.setdefault(
                    tc.index, {"id": "", "name": "", "arguments": ""}
                )
                if tc.id is not None:
                    entry["id"] = tc.id
                if tc.name is not None:
                    entry["name"] = tc.name
                if tc.arguments:
                    entry["arguments"] += tc.arguments

    for start in range(0, len(text), chunk_size):
        _consume(parser.feed(text[start : start + chunk_size]))
    _consume(parser.finalize())
    return "".join(content), calls


def test_bpe_split_tags_without_prefill():
    pieces = [
        "<",
        "think",
        ">",
        "\n",
        "step 1",
        ", step 2",
        "\n",
        "</",
        "think",
        ">",
        "\n",
        "final answer",
    ]
    rc, body = _collect_thinking(pieces, starts_in_thinking=False)
    assert rc == "step 1, step 2\n"
    assert body == "final answer"


def test_prefilled_prompt_starts_in_thinking():
    prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert prompt_starts_in_thinking(prompt) is True
    pieces = ["thinking...", "</", "think", ">\n", "Hello!"]
    rc, body = _collect_thinking(pieces, starts_in_thinking=True)
    assert rc == "thinking..."
    assert body == "Hello!"


def test_plain_content_and_false_prefix():
    pieces = ["<", "div", ">hello</div>"]
    rc, body = _collect_thinking(pieces, starts_in_thinking=False)
    assert rc == ""
    assert body == "<div>hello</div>"


def test_closed_empty_think_in_prompt():
    prompt = "<|im_start|>assistant\n<think>\n\n</think>\n"
    assert prompt_starts_in_thinking(prompt) is False


def test_split_thinking_offline():
    rc, body = split_thinking(
        "<think>\nreasoning\n</think>\nanswer", starts_in_thinking=False
    )
    assert rc == "reasoning"
    assert body == "answer"
    rc2, body2 = split_thinking("reasoning\n</think>\nanswer", starts_in_thinking=True)
    assert rc2 == "reasoning"
    assert body2 == "answer"


def test_custom_parser_config_tags_and_tokenizer_token_ids():
    cfg = ParserConfig(
        think_start_token="<thought>",
        think_end_token="</thought>",
        tool_call_start_token="<call>",
        tool_call_end_token="</call>",
        turn_start_token="<turn>",
        allow_bare_json=False,
    )
    tok = build_test_tokenizer(
        special_tokens=(
            "<unk>",
            "<pad>",
            "<thought>",
            "</thought>",
            "<call>",
            "</call>",
        )
    )
    assert (
        prompt_starts_in_thinking("<turn>user\nhi\n<turn>assistant\n<thought>\n", cfg)
        is True
    )
    assert (
        prompt_starts_in_thinking("<turn>assistant\n<thought>done</thought>\n", cfg)
        is False
    )

    parser = OutputParser.from_config(cfg, tokenizer=tok, starts_in_thinking=False)
    assert isinstance(parser, StreamParser)
    assert len(parser.stages) == 2
    think_stage, tool_stage = parser.stages
    assert isinstance(think_stage, ThinkTagParser)
    assert isinstance(tool_stage, JsonToolParser)
    think_open_id = think_stage.open_id
    think_close_id = think_stage.close_id
    tool_open_id = tool_stage.open_id
    tool_close_id = tool_stage.close_id
    assert None not in (think_open_id, think_close_id, tool_open_id, tool_close_id)

    deltas: List[ParsedDelta] = []
    deltas.extend(parser.feed("", delta_token_ids=[think_open_id]))
    deltas.extend(parser.feed("plan step"))
    deltas.extend(parser.feed("", delta_token_ids=[think_close_id]))
    deltas.extend(parser.feed("Calling. "))
    deltas.extend(parser.feed("", delta_token_ids=[tool_open_id]))
    deltas.extend(parser.feed('{"name": "ping", "arguments": {"n": 1}}'))
    deltas.extend(parser.feed("", delta_token_ids=[tool_close_id]))
    deltas.extend(parser.feed(" Done."))
    deltas.extend(parser.finalize())

    assert "".join(d.reasoning for d in deltas) == "plan step"
    assert "".join(d.content for d in deltas) == "Calling.  Done."
    tcs = [tc for d in deltas for tc in d.tool_calls]
    assert [tc.name for tc in tcs if tc.name is not None] == ["ping"]
    assert "".join(tc.arguments for tc in tcs) == '{"n": 1}'


def test_openai_builder_separates_reasoning():
    b = OpenAIResponseBuilder()
    b._resp_id = "chatcmpl-test"
    b._model = "astrai"
    b._created = 1
    b._parser = OutputParser.from_config(starts_in_thinking=False, enable_tools=False)

    ctx = GenContext(resp_id="chatcmpl-test", created=1, model="astrai")
    stop = StopInfo(finish_reason="stop")

    chunks = []
    for tok in ["<", "think", ">\n", "let me think", "</", "think", ">\n", "reply"]:
        chunks.extend(b.format_chunk(tok))
    chunks.extend(b.format_stream_end(ctx, stop))

    deltas = []
    for line in chunks:
        if line.startswith("data: "):
            obj = json.loads(line[6:])
            if "choices" in obj:
                deltas.append(obj["choices"][0]["delta"])
    rc_stream = "".join(d.get("reasoning_content", "") for d in deltas)
    content_stream = "".join(d.get("content", "") for d in deltas)
    assert rc_stream == "let me think"
    assert content_stream == "reply"

    resp = b.format_response(ctx, "<think>\nlet me think\n</think>\nreply", stop)
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == "let me think"
    assert msg["content"] == "reply"


@pytest.mark.parametrize(
    "source,expected",
    [
        ('{"city": "Beijing"}', '{"city": "Beijing"}'),
        ('{"a": {"b": {"c": {"d": 4}}}}', '{"a": {"b": {"c": {"d": 4}}}}'),
        (
            '{"active": true, "count": 0, "nick": null}',
            '{"active": true, "count": 0, "nick": null}',
        ),
        ('{"items": [1, 2, 3]}', '{"items": [1, 2, 3]}'),
        ('{"rows": [{"id": 1}, {"id": 2}]}', '{"rows": [{"id": 1}, {"id": 2}]}'),
        ('{"text": "Hello \U0001f30d"}', '{"text": "Hello \U0001f30d"}'),
        (r'{"text": "he said \"hello\""}', '{"text": "he said \\"hello\\""}'),
        (
            '{"code": "function(x) { return x + 1; }"}',
            '{"code": "function(x) { return x + 1; }"}',
        ),
        ('"just a string"', "just a string"),
        ("{}", "{}"),
    ],
    ids=[
        "object",
        "nested",
        "literals",
        "array",
        "object-array",
        "unicode",
        "escaped",
        "braces",
        "string",
        "empty",
    ],
)
def test_complete_arguments_preserve_source(source, expected):
    parsed = JsonToolParser().parse_complete(
        '{"name": "f", "arguments": ' + source + "}"
    )
    assert parsed.content == ""
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "f"
    assert parsed.tool_calls[0].arguments == expected


@pytest.mark.parametrize("prefix", ["", "Some text. "])
def test_complete_multiple_calls_preserve_content_order_and_ids(prefix):
    body = prefix + '{"name": "f1", "arguments": {"a": 1}}{"name": "f2"}'
    parsed = JsonToolParser().parse_complete(body)
    assert parsed.content == prefix.strip()
    assert [(c.index, c.name, c.arguments) for c in parsed.tool_calls] == [
        (0, "f1", '{"a": 1}'),
        (1, "f2", ""),
    ]
    identifiers = [c.id for c in parsed.tool_calls]
    assert len(set(identifiers)) == 2
    assert all(
        identifier is not None and identifier.startswith("call_")
        for identifier in identifiers
    )


@pytest.mark.parametrize(
    "body",
    ["Hello world", '{"not_a_tool": true}', '{"nam', '{"name": "f", "arguments": {"x"'],
)
def test_complete_ignores_plain_or_unfinished_calls(body):
    parsed = JsonToolParser().parse_complete(body)
    assert parsed.tool_calls == ()
    assert parsed.content == body


@pytest.mark.parametrize(
    "body,arguments",
    [
        ('{"name": "f", "arguments": {"city"', '{"city"'),
        ('{"name": "f", "arguments": {"a": {"b": ', '{"a": {"b":'),
        ('{"name": "f", "arguments": {"items": [1, 2, ', '{"items": [1, 2,'),
    ],
)
def test_partial_calls_emit_available_name_and_arguments(body, arguments):
    parser = JsonToolParser()
    deltas = parser.feed(body)
    tcs = [tc for d in deltas for tc in d.tool_calls]
    assert [tc.name for tc in tcs if tc.name is not None] == ["f"]
    assert "".join(tc.arguments for tc in tcs) == arguments


@pytest.mark.parametrize(
    "body,arguments",
    [
        (
            '{"name": "deep", "arguments": {"a": {"b": {"c": 42}}}}',
            '{"a": {"b": {"c": 42}}}',
        ),
        (
            '{"name": "translate", "arguments": {"text": "Hello \U0001f30d"}}',
            '{"text": "Hello \U0001f30d"}',
        ),
        ('{"name": "add", "arguments": {"items": [1, 2, 3]}}', '{"items": [1, 2, 3]}'),
        (
            r'{"name":"echo","arguments":{"text":"a{b}c \"quoted\""}}',
            '{"text":"a{b}c \\"quoted\\""}',
        ),
        ('{"name":"ping","arguments":{}}', "{}"),
        (
            '{"name": "get_weather","arguments": {"city":"Beijing","unit":"c"}}',
            '{"city":"Beijing","unit":"c"}',
        ),
    ],
)
def test_streamed_arguments_match_complete_source(body, arguments):
    parser = JsonToolParser()
    _, calls = _simulate_tool_streaming(parser, body, chunk_size=1)
    expected_name = json.loads(body)["name"]
    completed = parser.parse_complete(body).tool_calls
    assert list(calls) == [0]
    assert calls[0]["name"] == expected_name
    assert calls[0]["arguments"] == arguments
    assert (completed[0].name, completed[0].arguments) == (expected_name, arguments)
    assert json.loads(calls[0]["arguments"]) == json.loads(body)["arguments"]


def test_feed_incremental_text():
    parser = JsonToolParser()
    assert parser.feed("He") == [ParsedDelta(content="He")]
    assert parser.feed("llo") == [ParsedDelta(content="llo")]
    assert parser.feed("") == []


def test_feed_content_after_bare_tool_call_is_not_emitted():
    parser = JsonToolParser()
    deltas = parser.feed('{"name": "f", "arguments": {}} trailing text')
    deltas.extend(parser.finalize())
    assert parser.has_tool_calls
    assert not any("trailing" in d.content for d in deltas)


def test_streaming_token_by_token_text_then_tool():
    parser = JsonToolParser()
    parts = [
        "I'll ",
        "check ",
        "that. ",
        '{"',
        'name": "search", ',
        '"arguments": {"q": "hello"}}',
    ]
    content_chunks: List[str] = []
    tool_names: List[str] = []
    for part in parts:
        for delta in parser.feed(part):
            if delta.content:
                content_chunks.append(delta.content)
            for tc in delta.tool_calls:
                if tc.name is not None:
                    tool_names.append(tc.name)
    assert "I'll check that." in "".join(content_chunks)
    assert tool_names == ["search"]


def test_streaming_args_diff_only_emits_new_bytes():
    parser = JsonToolParser()
    step1 = parser.feed('{"name": "f", "arguments": {"city": "Bei')
    step2 = parser.feed('jing"}}')
    chunks1 = [tc.arguments for d in step1 for tc in d.tool_calls if tc.arguments]
    chunks2 = [tc.arguments for d in step2 for tc in d.tool_calls if tc.arguments]
    assert chunks1 == ['{"city": "Bei']
    assert chunks2 == ['jing"}']


def test_streaming_distinct_tool_call_ids():
    parser = JsonToolParser()
    text = '{"name": "f1", "arguments": {"a": 1}}{"name": "f2", "arguments": {"b": 2}}'
    _, calls = _simulate_tool_streaming(parser, text, chunk_size=1)
    assert list(calls) == [0, 1]
    assert [call["name"] for call in calls.values()] == ["f1", "f2"]
    assert [call["arguments"] for call in calls.values()] == ['{"a": 1}', '{"b": 2}']
    identifiers = [call["id"] for call in calls.values()]
    assert len(set(identifiers)) == 2
    assert all(identifier.startswith("call_") for identifier in identifiers)


def test_feed_then_parse_complete_same_instance():
    parser = JsonToolParser()
    body = '{"name": "get_weather", "arguments": {"city": "Beijing"}}'
    parser.feed(body)
    parsed = parser.parse_complete(body)
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "get_weather"
    assert parser.has_tool_calls


def test_streaming_partial_name_prefix_never_leaks_into_content():
    parser = JsonToolParser()
    parts = ["Hello ", "{", '"', "n", "a", "m", "e", '"']
    emitted = [d.content for part in parts for d in parser.feed(part) if d.content]
    assert "".join(emitted) == "Hello "


def test_finalize_flushes_withheld_plain_json_content():
    parser = JsonToolParser()
    text = 'Answer: {"price": 1}'
    deltas = parser.feed(text) + parser.finalize()
    assert "".join(d.content for d in deltas) == text
    assert not parser.has_tool_calls
    assert parser.finalize() == []


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
@pytest.mark.parametrize(
    "prefix,middle,suffix", [("", "", ""), ("Checking. ", "\nNext city. ", " Done.")]
)
def test_tagged_calls_preserve_text_and_stream_boundaries(
    chunk_size, prefix, middle, suffix
):
    calls = [
        {"name": "weather", "arguments": {"city": "London", "note": "</tool_call>"}},
        {"name": "weather", "arguments": {"city": "Montr\u00e9al"}},
    ]
    blocks = [
        "<tool_call>\n" + json.dumps(c, ensure_ascii=False) + "\n</tool_call>"
        for c in calls
    ]
    body = prefix + blocks[0] + middle + blocks[1] + suffix
    parser = JsonToolParser()
    content, actual = _simulate_tool_streaming(parser, body, chunk_size=chunk_size)
    assert content == prefix + middle + suffix
    assert len({r["id"] for r in actual.values()}) == 2
    assert [r["name"] for r in actual.values()] == ["weather", "weather"]
    assert [json.loads(r["arguments"]) for r in actual.values()] == [
        c["arguments"] for c in calls
    ]
    complete = parser.parse_complete(body)
    assert complete.content == content.strip()
    assert [(c.name, c.arguments) for c in complete.tool_calls] == [
        (r["name"], r["arguments"]) for r in actual.values()
    ]


@pytest.mark.parametrize(
    "body",
    [
        "Use <tool_call> tags when calling a tool.",
        "Literal <tool_call>not JSON</tool_call> example.",
        "Incomplete <tool_ca",
        '<tool_call>{"city": "London"}</tool_call>',
    ],
)
def test_literal_or_invalid_tool_tags_remain_content(body):
    parser = JsonToolParser()
    content, calls = _simulate_tool_streaming(parser, body, chunk_size=1)
    assert content == body
    assert calls == {}
    complete = parser.parse_complete(body)
    assert complete.content == body
    assert complete.tool_calls == ()
    assert not parser.has_tool_calls


def test_streaming_string_arguments_preserve_content_escapes_and_surrogates():
    parser = JsonToolParser()
    chunks = [
        '{"name": "f", "arguments": "abc',
        "def\\",
        'n\\"hi\\"\\u00',
        "41\\uD83D",
        '\\uDE00"}',
    ]
    emitted = [
        tc.arguments
        for piece in chunks
        for delta in parser.feed(piece)
        for tc in delta.tool_calls
        if tc.arguments
    ]
    assert "".join(emitted) == 'abcdef\n"hi"A\U0001f600'


def test_hermes_mode_ignores_bare_json_in_prose():
    cfg = ParserConfig(tool_parser="hermes")
    parser = OutputParser.from_config(cfg)
    text = (
        'Plain json {"name": "not_tagged", "arguments": {"x": 1}} '
        '<tool_call>{"name": "real", "arguments": {"y": 2}}</tool_call>'
    )
    deltas = parser.feed(text) + parser.finalize()
    content = "".join(d.content for d in deltas)
    tcs = [tc for d in deltas for tc in d.tool_calls]
    assert content == 'Plain json {"name": "not_tagged", "arguments": {"x": 1}} '
    assert [tc.name for tc in tcs if tc.name is not None] == ["real"]
    assert "".join(tc.arguments for tc in tcs) == '{"y": 2}'


def test_output_parser_end_to_end_and_custom_registration():
    assert "think" in list_reasoning_parsers()
    assert "json" in list_tool_parsers()
    assert "hermes" in list_tool_parsers()

    with pytest.raises(ValueError, match="Unknown reasoning parser"):
        OutputParser.from_config(ParserConfig(reasoning_parser="missing"))
    with pytest.raises(ValueError, match="Unknown tool parser"):
        OutputParser.from_config(ParserConfig(tool_parser="missing"))

    class DummyReasoning(StreamParser):
        def __init__(self, **_kwargs) -> None:
            pass

        def feed(self, text: str, delta_token_ids=None) -> List[ParsedDelta]:
            return [ParsedDelta(reasoning=text)] if text else []

        def finalize(self) -> List[ParsedDelta]:
            return []

        def parse_complete(self, text: str) -> ParsedDelta:
            return ParsedDelta(reasoning=text)

    class DummyTool(StreamParser):
        def __init__(self, **_kwargs) -> None:
            pass

        def feed(self, text: str, delta_token_ids=None) -> List[ParsedDelta]:
            return [ParsedDelta(content=text)] if text else []

        def finalize(self) -> List[ParsedDelta]:
            return []

        def parse_complete(self, text: str) -> ParsedDelta:
            return ParsedDelta(content=text)

    try:
        register_reasoning_parser("custom_r")(DummyReasoning)
        register_tool_parser("custom_t")(DummyTool)
        pipe = OutputParser.from_config(
            ParserConfig(reasoning_parser="custom_r", tool_parser="custom_t")
        )
        assert pipe.feed("hi") == [ParsedDelta(reasoning="hi")]
        msg = pipe.parse_complete("hi")
        assert msg == ParsedDelta(reasoning="hi", content="", tool_calls=())
    finally:
        REASONING_PARSERS.pop("custom_r", None)
        TOOL_PARSERS.pop("custom_t", None)


def test_streaming_output_parser_scales_linearly():
    pipe = OutputParser.from_config(ParserConfig())
    t0 = time.perf_counter()
    pipe.feed("<think>\n")
    for _ in range(500):
        pipe.feed("reasoning step ")
    pipe.feed("\n</think>\n")
    for i in range(3500):
        pipe.feed(f"tok{i} ")
        if i % 500 == 0:
            pipe.feed('<tool_call>{"name": "f", "arguments": {"i": 1}}</tool_call>')
    pipe.finalize()
    elapsed = time.perf_counter() - t0
    assert pipe.has_tool_calls
    assert elapsed < 0.5, f"Streaming parser regressed to O(N^2): {elapsed:.3f}s"


def test_leaf_parsers_and_composite_require_no_parser_config():
    think = ThinkTagParser(open_tag="<thought>", close_tag="</thought>")
    tool = JsonToolParser(open_tag="<call>", close_tag="</call>", allow_bare_json=False)
    pipe = OutputParser([think, tool])

    raw = (
        '<thought>step</thought>Hi <call>{"name": "ping", "arguments": {"x": 1}}</call>'
    )
    assert think.parse_complete("<thought>step</thought>Hi") == ParsedDelta(
        reasoning="step", content="Hi"
    )
    complete = pipe.parse_complete(raw)
    assert complete.reasoning == "step"
    assert complete.content == "Hi"
    assert [(c.name, c.arguments) for c in complete.tool_calls] == [
        ("ping", '{"x": 1}')
    ]


def test_parser_tokens_resolved_from_model_tokenizer():
    tok = build_test_tokenizer(
        special_tokens=(
            "<unk>",
            "<pad>",
            "<|turn_start|>",
            "<|turn_end|>",
            "<reason>",
            "</reason>",
        ),
        special_token_map={
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "eos_token": "<|turn_end|>",
            "additional_special_tokens": ["<|turn_start|>", "<|turn_end|>"],
            "think_start_token": "<reason>",
            "think_end_token": "</reason>",
        },
    )
    prompt = (
        "<|turn_start|>user\n<reason>old<|turn_end|>\n"
        "<|turn_start|>assistant\n<reason>\n"
    )
    assert prompt_starts_in_thinking(prompt, tokenizer=tok) is True
    assert (
        prompt_starts_in_thinking(
            "<|turn_start|>assistant\n<reason>done</reason>\n", tokenizer=tok
        )
        is False
    )

    parser = OutputParser.from_config(tokenizer=tok)
    think_stage = parser.stages[0]
    assert isinstance(think_stage, ThinkTagParser)
    assert think_stage.open_tag == "<reason>"
    assert think_stage.close_tag == "</reason>"
    assert think_stage.open_id is not None
    assert think_stage.close_id is not None
