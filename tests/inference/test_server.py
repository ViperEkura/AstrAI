"""HTTP protocol conversion and one real CPU inference roundtrip."""

import json
from pathlib import Path

import pytest
import torch

from astrai.inference import build_engine, get_app
from astrai.inference.engine.tracker import StreamChunk
from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.serialization import save_model
from tests.support.models import make_tiny_config
from tests.support.tokenizers import CHAT_TEMPLATE, build_test_tokenizer


@pytest.mark.parametrize("loaded", [False, True])
def test_health_reports_model_availability(client, mock_engine, loaded):
    get_app().state.engine = mock_engine if loaded else None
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

    loaded_model.generate_events.return_value = events()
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
                payload["choices"][0] for payload in payloads if "choices" in payload
            ]
            assert choices[0]["delta"]["role"] == "assistant"
            assert (
                "".join(choice["delta"].get("content", "") for choice in choices)
                == "Hello world"
            )
            assert choices[-1]["finish_reason"] == "length"
            usage = payloads[-1]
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
    loaded_model.generate_events.assert_not_called()


def test_chat_does_not_relabel_internal_value_errors(client, loaded_model):
    loaded_model.tokenizer.apply_chat_template.side_effect = ValueError(
        "internal failure"
    )
    with pytest.raises(ValueError, match="internal failure"):
        client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )
    loaded_model.generate_events.assert_not_called()


def test_chat_completions_real_engine(tmp_path, client):
    """POST /v1/chat/completions with a real tiny model and tokenizer."""
    cfg = make_tiny_config(vocab_size=256)
    model = AutoRegressiveLM(cfg).eval()
    save_model(cfg.to_dict(), model.state_dict(), str(tmp_path))

    tokenizer = build_test_tokenizer(vocab_size=256, chat_template=CHAT_TEMPLATE)
    tokenizer.save_pretrained(str(tmp_path))

    engine = build_engine(
        Path(tmp_path),
        device="cpu",
        dtype=torch.float32,
        max_batch_size=1,
        max_seq_len=64,
    )
    try:
        get_app().state.engine = engine
        response = client.post(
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
    finally:
        engine.shutdown()
        get_app().state.engine = None


def test_chat_thinking_option_reaches_template(client, loaded_model):
    loaded_model.tokenizer = build_test_tokenizer(
        chat_template="{{ 'on' if enable_thinking else 'off' }}"
    )

    async def events():
        yield StreamChunk("ok", [1], True)

    for value, expected in [(True, "on"), (False, "off")]:
        loaded_model.generate_events.return_value = events()
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": {"enable_thinking": value},
            },
        )
        assert response.status_code == 200
        args, kwargs = loaded_model.generate_events.call_args
        assert (args[0] if args else kwargs["prompt"]) == expected


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize(
    ("finish_reason", "error_code", "error_message", "expected_status"),
    [
        ("aborted", None, None, 500),
        ("rejected", "kv_cache_allocation_failed", "out of kv cache", 503),
        ("aborted", "worker_error", "cuda failure", 500),
    ],
)
def test_non_stream_errors_return_5xx(
    client,
    loaded_model,
    protocol,
    finish_reason,
    error_code,
    error_message,
    expected_status,
):
    async def events():
        yield StreamChunk("partial", [1], False)
        final = StreamChunk("", [], False)
        final.finish_reason = finish_reason
        final.prompt_tokens = 2
        final.completion_tokens = 1
        final.error_code = error_code
        final.error_message = error_message
        yield final

    loaded_model.generate_events.return_value = events()
    endpoint = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    response = client.post(
        endpoint,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": False},
    )
    assert response.status_code == expected_status
    if error_message:
        assert error_message in response.json()["detail"]


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize(
    ("finish_reason", "error_code", "error_message"),
    [
        ("aborted", "worker_error", "cuda failure"),
        ("rejected", "kv_cache_allocation_failed", "out of kv cache"),
    ],
)
def test_stream_errors_emit_error_event_without_normal_stop(
    client, loaded_model, protocol, finish_reason, error_code, error_message
):
    async def events():
        final = StreamChunk("", [], False)
        final.finish_reason = finish_reason
        final.prompt_tokens = 2
        final.completion_tokens = 0
        final.error_code = error_code
        final.error_message = error_message
        yield final

    loaded_model.generate_events.return_value = events()
    endpoint = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    response = client.post(
        endpoint,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    assert response.status_code == 200
    lines = response.text.splitlines()
    assert "data: [DONE]" not in lines
    payloads = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
    assert len(payloads) == 1
    assert "error" in payloads[0]
    assert payloads[0]["error"]["message"] == error_message
    if protocol == "anthropic":
        assert "event: error" in lines
        assert payloads[0]["type"] == "error"
        assert payloads[0]["error"]["type"] == (
            "overloaded_error" if finish_reason == "rejected" else "api_error"
        )
    else:
        assert payloads[0]["error"]["code"] == error_code


def test_openai_streaming_with_tools_single_role_chunk_and_real_created(
    client, loaded_model
):
    async def events():
        yield StreamChunk('{"name": "weather", ', [1], False)
        final = StreamChunk('"arguments": {"city": "Tokyo"}}', [2], False)
        final.finish_reason = "stop"
        final.prompt_tokens = 4
        final.completion_tokens = 2
        yield final

    loaded_model.generate_events.return_value = events()
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Weather?"}],
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": {}},
                }
            ],
        },
    )
    assert response.status_code == 200
    payloads = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    chunk_payloads = [p for p in payloads if "choices" in p]
    role_chunks = [
        p for p in chunk_payloads if p["choices"][0]["delta"].get("role") == "assistant"
    ]
    assert len(role_chunks) == 1
    assert all(p["created"] > 0 for p in chunk_payloads)
    assert len({p["created"] for p in chunk_payloads}) == 1
    assert chunk_payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_anthropic_extracts_all_text_blocks(client, loaded_model):
    loaded_model.tokenizer = build_test_tokenizer(chat_template=CHAT_TEMPLATE)

    async def events():
        final = StreamChunk("ok", [1], False)
        final.finish_reason = "stop"
        final.prompt_tokens = 2
        final.completion_tokens = 1
        yield final

    loaded_model.generate_events.return_value = events()
    response = client.post(
        "/v1/messages",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "image", "source": {}},
                        {"type": "text", "text": "world!"},
                    ],
                }
            ],
            "stream": False,
        },
    )
    assert response.status_code == 200
    args, kwargs = loaded_model.generate_events.call_args
    prompt = args[0] if args else kwargs["prompt"]
    assert "Hello world!" in prompt


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize("stream", [False, True])
def test_top_p_zero_rejected_with_422(client, loaded_model, protocol, stream):
    endpoint = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    response = client.post(
        endpoint,
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": stream,
            "top_p": 0.0,
        },
    )
    assert response.status_code == 422
    loaded_model.generate_events.assert_not_called()


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_streaming_validation_error_returns_http_400_before_sse(
    client, loaded_model, protocol
):
    loaded_model.generate_events.side_effect = ValueError("top_p must be in (0, 1]")
    endpoint = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    response = client.post(
        endpoint,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "top_p must be in (0, 1]"}
