"""HTTP protocol conversion and one real CPU inference roundtrip."""

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from astrai.inference import EngineConfig, create_app
from astrai.inference.engine.tracker import StreamChunk
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.serialization import save_model
from tests.support.models import make_tiny_config
from tests.support.tokenizers import CHAT_TEMPLATE, build_test_tokenizer


@pytest.mark.parametrize("loaded", [False, True])
def test_health_reports_model_availability(app, client, mock_engine, loaded):
    app.state.engine = mock_engine if loaded else None
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": loaded}


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize("stream", [False, True])
def test_http_protocol_preserves_text_usage_and_terminal_sequence(
    client, loaded_model, protocol, stream
):
    closed = []

    async def events():
        try:
            yield StreamChunk("Hello ", [1], False)
            final = StreamChunk("world", [2], False)
            final.finish_reason = "length"
            final.prompt_tokens = 3
            final.completion_tokens = 2
            yield final
        finally:
            closed.append(True)

    loaded_model.stream.return_value = events()
    endpoint = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    response = client.post(
        endpoint,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": stream},
    )
    assert response.status_code == 200
    assert closed == [True]
    if stream:
        lines = response.text.splitlines()
        assert lines.count("data: [DONE]") == 1
        payloads = [
            json.loads(line[6:])
            for line in lines
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        if protocol == "openai":
            choices = [
                payload["choices"][0] for payload in payloads if payload["choices"]
            ]
            assert choices[0]["delta"]["role"] == "assistant"
            assert (
                "".join(choice["delta"].get("content", "") for choice in choices)
                == "Hello world"
            )
            assert choices[-1]["finish_reason"] == "length"
            for payload in payloads:
                assert payload["object"] == "chat.completion.chunk"
                assert payload["created"] > 0
                assert isinstance(payload["choices"], list)
            usage = payloads[-1]["usage"]
            assert payloads[-1]["choices"] == []
        else:
            assert [payload["type"] for payload in payloads] == [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
            assert (
                "".join(
                    payload["delta"]["text"]
                    for payload in payloads
                    if payload["type"] == "content_block_delta"
                )
                == "Hello world"
            )
            assert payloads[-2]["delta"]["stop_reason"] == "max_tokens"
            usage = payloads[-2]["usage"]
    else:
        payload = response.json()
        usage = payload["usage"]
        if protocol == "openai":
            assert payload["object"] == "chat.completion"
            assert payload["choices"][0]["message"]["content"] == "Hello world"
            assert payload["choices"][0]["finish_reason"] == "length"
        else:
            assert payload["type"] == "message"
            assert payload["role"] == "assistant"
            assert payload["content"] == [{"type": "text", "text": "Hello world"}]
            assert payload["stop_reason"] == "max_tokens"
    expected_usage = (
        {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        if protocol == "openai"
        else {"input_tokens": 3, "output_tokens": 2}
    )
    assert usage == expected_usage


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "arguments,detail",
    [
        ("{bad", "Tool arguments must contain valid JSON"),
        ("[]", "Tool arguments must be a JSON object"),
    ],
)
def test_chat_rejects_invalid_tool_arguments(
    client, loaded_model, stream, arguments, detail
):
    loaded_model.tokenizer = build_test_tokenizer(chat_template=CHAT_TEMPLATE)
    response = client.post(
        "/v1/chat/completions",
        json={
            "stream": stream,
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": arguments},
                        }
                    ],
                }
            ],
        },
    )
    assert response.status_code == 400
    assert response.json() == {"detail": detail}
    loaded_model.stream.assert_not_called()


def test_chat_does_not_relabel_internal_value_errors(client, loaded_model):
    loaded_model.tokenizer.apply_chat_template.side_effect = ValueError(
        "internal failure"
    )
    with pytest.raises(ValueError, match="internal failure"):
        client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )
    loaded_model.stream.assert_not_called()


def test_chat_completions_real_engine(tmp_path):
    """POST /v1/chat/completions with a real tiny model loaded via app lifespan."""
    cfg = make_tiny_config(vocab_size=256)
    model = AutoRegressiveLM(cfg).eval()
    save_model(cfg.to_dict(), model.state_dict(), str(tmp_path))

    tokenizer = build_test_tokenizer(vocab_size=256, chat_template=CHAT_TEMPLATE)
    tokenizer.save_pretrained(str(tmp_path))

    app = create_app(
        param_path=Path(tmp_path),
        engine_config=EngineConfig(
            device="cpu",
            dtype=torch.float32,
            max_batch_size=1,
            max_seq_len=64,
        ),
    )
    with TestClient(app) as real_client:
        response = real_client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        assert isinstance(content, str)
        assert data["usage"]["completion_tokens"] > 0
    assert app.state.engine is None


def test_create_app_isolates_instances_and_external_engine_ownership(mock_engine):
    app_a = create_app(
        engine=mock_engine,
        reasoning_parser="think",
        tool_call_parser="hermes",
    )
    app_b = create_app()
    assert app_a is not app_b
    assert app_a.state.reasoning_parser == "think"
    assert app_a.state.tool_call_parser == "hermes"
    assert app_b.state.reasoning_parser is None
    assert app_b.state.tool_call_parser is None

    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        assert client_a.get("/health").json() == {"status": "ok", "model_loaded": True}
        assert client_b.get("/health").json() == {"status": "ok", "model_loaded": False}

    # Caller-injected engine must not be shut down by app lifespan.
    mock_engine.shutdown.assert_not_called()

    with pytest.raises(ValueError, match="not both"):
        create_app(engine=mock_engine, param_path=Path("/tmp/model"))
    with pytest.raises(ValueError, match="Unknown reasoning parser"):
        create_app(reasoning_parser="missing")


def test_default_server_app_passes_through_pretrained_text_without_parsing(mock_engine):
    async def events():
        final = StreamChunk("<think>literal</think> answer", [1, 2], False)
        final.finish_reason = "stop"
        yield final

    mock_engine.stream.return_value = events()
    pretrained_client = TestClient(create_app(engine=mock_engine))
    response = pretrained_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": False},
    )
    assert response.status_code == 200
    msg = response.json()["choices"][0]["message"]
    assert "reasoning_content" not in msg
    assert msg["content"] == "<think>literal</think> answer"


def test_chat_thinking_option_reaches_template(client, loaded_model):
    loaded_model.tokenizer = build_test_tokenizer(
        chat_template="{{ 'on' if enable_thinking else 'off' }}"
    )

    async def events():
        yield StreamChunk("ok", [1], True)

    for value, expected in [(True, "on"), (False, "off")]:
        loaded_model.stream.return_value = events()
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": {"enable_thinking": value},
            },
        )
        assert response.status_code == 200
        args, kwargs = loaded_model.stream.call_args
        assert (args[0] if args else kwargs["prompt"]) == expected


@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_thinking_and_tool_use(mock_engine, stream):
    client = TestClient(
        create_app(
            engine=mock_engine,
            reasoning_parser="think",
            tool_call_parser="json",
        )
    )
    loaded_model = mock_engine

    async def events():
        yield StreamChunk("<think>\nplan", [1, 2], False)
        yield StreamChunk("\n</think>\nChecking. ", [3, 4], False)
        yield StreamChunk(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "BJ"}}</tool_call>',
            [5, 6],
            False,
        )
        final = StreamChunk("", [], False)
        final.finish_reason = "stop"
        final.prompt_tokens = 6
        final.completion_tokens = 6
        yield final

    loaded_model.stream.return_value = events()
    response = client.post(
        "/v1/messages",
        json={
            "messages": [{"role": "user", "content": "Weather?"}],
            "stream": stream,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get city weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
        },
    )
    assert response.status_code == 200
    if stream:
        payloads = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        starts = [
            p["content_block"] for p in payloads if p["type"] == "content_block_start"
        ]
        assert [b["type"] for b in starts] == ["thinking", "text", "tool_use"]
        assert starts[2]["name"] == "get_weather"
        thinking = "".join(
            p["delta"]["thinking"]
            for p in payloads
            if p["type"] == "content_block_delta"
            and p["delta"]["type"] == "thinking_delta"
        )
        text = "".join(
            p["delta"]["text"]
            for p in payloads
            if p["type"] == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        raw_input = "".join(
            p["delta"]["partial_json"]
            for p in payloads
            if p["type"] == "content_block_delta"
            and p["delta"]["type"] == "input_json_delta"
        )
        assert thinking.strip() == "plan"
        assert text == "Checking. "
        assert json.loads(raw_input) == {"city": "BJ"}
        msg_delta = [p for p in payloads if p["type"] == "message_delta"][-1]
        assert msg_delta["delta"]["stop_reason"] == "tool_use"
    else:
        payload = response.json()
        assert payload["stop_reason"] == "tool_use"
        assert [b["type"] for b in payload["content"]] == [
            "thinking",
            "text",
            "tool_use",
        ]
        assert payload["content"][0]["thinking"] == "plan"
        assert payload["content"][1]["text"] == "Checking."
        assert payload["content"][2]["name"] == "get_weather"
        assert payload["content"][2]["input"] == {"city": "BJ"}


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "finish_reason,expected_status",
    [("aborted", 500), ("rejected", 503)],
)
def test_http_non_stream_raises_5xx_on_engine_failure(
    client, loaded_model, protocol, finish_reason, expected_status
):
    async def events():
        chunk = StreamChunk("", [], False)
        chunk.finish_reason = finish_reason
        chunk.error_message = f"engine {finish_reason}"
        yield chunk

    loaded_model.stream.return_value = events()
    endpoint = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    response = client.post(
        endpoint,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": False},
    )
    assert response.status_code == expected_status
    assert f"engine {finish_reason}" in response.json()["detail"]


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize("finish_reason", ["aborted", "rejected"])
def test_http_stream_emits_error_event_on_engine_failure(
    client, loaded_model, protocol, finish_reason
):
    async def events():
        chunk = StreamChunk("", [], False)
        chunk.finish_reason = finish_reason
        chunk.error_message = "kv failure"
        yield chunk

    loaded_model.stream.return_value = events()
    endpoint = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    response = client.post(
        endpoint,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    assert response.status_code == 200
    payloads = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert any("error" in p for p in payloads)
    assert not any(
        p.get("choices", [{}])[0].get("finish_reason") == "stop" for p in payloads
    )
    assert not any(
        p.get("delta", {}).get("stop_reason") == "end_turn" for p in payloads
    )


def test_openai_tool_stream_emits_single_role_and_real_created(mock_engine):
    async def events():
        yield StreamChunk(
            '{"name": "get_weather", "arguments": {"city": "BJ"}}', [1, 2], False
        )
        final = StreamChunk("", [], False)
        final.finish_reason = "stop"
        final.prompt_tokens = 4
        final.completion_tokens = 2
        yield final

    mock_engine.stream.return_value = events()
    tool_client = TestClient(create_app(engine=mock_engine, tool_call_parser="json"))
    response = tool_client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "weather?"}],
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {}},
                }
            ],
        },
    )
    assert response.status_code == 200
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    choice_chunks = [c for c in chunks if c["choices"]]
    role_chunks = [c for c in choice_chunks if "role" in c["choices"][0]["delta"]]
    assert len(role_chunks) == 1
    assert all(c["created"] > 0 for c in choice_chunks)


def test_anthropic_extracts_all_text_blocks(client, loaded_model):
    loaded_model.tokenizer = build_test_tokenizer(
        chat_template="{% for m in messages %}{{ m.content }}{% endfor %}"
    )

    async def events():
        final = StreamChunk("ok", [1], False)
        final.finish_reason = "stop"
        yield final

    loaded_model.stream.return_value = events()
    response = client.post(
        "/v1/messages",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "image", "source": {}},
                        {"type": "text", "text": "world"},
                    ],
                }
            ]
        },
    )
    assert response.status_code == 200
    args, _ = loaded_model.stream.call_args
    assert args[0] == "Hello world"


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("stream", [False, True])
def test_server_rejects_zero_top_p_before_streaming(
    client, loaded_model, endpoint, stream
):
    response = client.post(
        endpoint,
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "top_p": 0.0,
            "stream": stream,
        },
    )
    assert response.status_code == 422
    loaded_model.stream.assert_not_called()
