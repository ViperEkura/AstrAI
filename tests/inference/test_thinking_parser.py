"""Tests for ThinkingStreamParser and OpenAI reasoning_content separation."""

import json

from astrai.inference.server.openai import OpenAIResponseBuilder
from astrai.inference.server.sse import GenContext, StopInfo
from astrai.inference.server.thinking_parser import (
    ThinkingStreamParser,
    prompt_starts_in_thinking,
    split_thinking,
)


def _collect(pieces, *, starts_in_thinking=False):
    p = ThinkingStreamParser(starts_in_thinking=starts_in_thinking)
    rc, body = [], []
    for piece in pieces:
        for k, v in p.feed(piece):
            (rc if k == "reasoning_content" else body).append(v)
    for k, v in p.finalize():
        (rc if k == "reasoning_content" else body).append(v)
    return "".join(rc), "".join(body)


def test_bpe_split_tags_without_prefill():
    # Simulates BPE-split <think> = ['<', 'think', '>'] and </think> = ['</', 'think', '>']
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
    rc, body = _collect(pieces, starts_in_thinking=False)
    assert rc == "step 1, step 2\n"
    assert body == "final answer"


def test_prefilled_prompt_starts_in_thinking():
    prompt = "<｜im▁start｜>user\nhi<｜im▁end｜>\n<｜im▁start｜>assistant\n<think>\n"
    assert prompt_starts_in_thinking(prompt) is True
    pieces = ["thinking...", "</", "think", ">\n", "Hello!"]
    rc, body = _collect(pieces, starts_in_thinking=True)
    assert rc == "thinking..."
    assert body == "Hello!"


def test_plain_content_and_false_prefix():
    pieces = ["<", "div", ">hello</div>"]
    rc, body = _collect(pieces, starts_in_thinking=False)
    assert rc == ""
    assert body == "<div>hello</div>"


def test_closed_empty_think_in_prompt():
    prompt = "<｜im▁start｜>assistant\n<think>\n\n</think>\n"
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


def test_openai_builder_separates_reasoning():
    b = OpenAIResponseBuilder()
    b._resp_id = "chatcmpl-test"
    b._model = "astrai"
    b._parser = None
    b._starts_in_thinking = False
    b._thinking_parser = ThinkingStreamParser(starts_in_thinking=False)
    b._content_started = False
    b._body = ""

    ctx = GenContext(resp_id="chatcmpl-test", created=1, model="astrai")
    stop = StopInfo(finish_reason="stop")

    # Streaming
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

    # Non-streaming
    resp = b.format_response(ctx, "<think>\nlet me think\n</think>\nreply", stop)
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == "let me think"
    assert msg["content"] == "reply"
