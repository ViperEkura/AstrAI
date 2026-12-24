# Inference

## Engine API

```python
import asyncio
from astrai.inference import EngineConfig, InferenceEngine, SamplingParams

with InferenceEngine.from_path("./params", config=EngineConfig(max_batch_size=4)) as engine:
    sampling = SamplingParams(temperature=0.8, top_p=0.95)
    print(engine.generate(["Hello"], sampling=sampling, max_tokens=128)[0])

    async def demo_stream():
        async for chunk in engine.stream("Hello", sampling=sampling, max_tokens=128):
            print(chunk.text, end="", flush=True)

    asyncio.run(demo_stream())
```

`generate(prompts)` is strictly synchronous and returns `List[str]` in input
order. `generate_completed(prompts)` yields `(index, text)` pairs as each
request finishes through a sliding window. `stream(prompt)` yields structured
`StreamChunk` updates asynchronously with incremental `delta_token_ids`, text
and terminal usage; consumers needing token history accumulate those deltas.
`score(pairs)` and `score_tokens(pairs)` compute teacher-forced summed and
per-token log-probabilities respectively; a pair with an empty prompt or target
side returns `None` at its position in the batch.

Prompt and output tokens share the sequence limit. When a prompt reaches that
limit it is truncated while reserving headroom for the effective `max_tokens`
budget (at least one token when no explicit budget is supplied).

When `sampling` is omitted, the engine uses defaults resolved via
`SamplingParams.from_hf(model.generation_config)` (greedy when
`do_sample=False`). When an explicit `SamplingParams` is passed,
`temperature == 0.0` runs greedy decoding and `temperature > 0.0` samples.
See [generation configuration](../developer/huggingface.md#tokenizer-and-generation-files)
for EOS and length precedence.

## Thinking in chat requests

The streaming chat CLI passes `enable_thinking=False` by default. Pass `--enable-thinking`
to request thinking. HTTP clients can send `"chat_template_kwargs": {"enable_thinking": true}`
or `false` to `/v1/chat/completions`; omitting the field uses the checkpoint
default. Python callers can pass `enable_thinking=True` or
`False` to `tokenizer.apply_chat_template` before generation.

The checkpoint chat template decides how to render this option. A template
that ignores the variable renders its usual prompt for either setting.

## Cache and backend selection

The default contiguous cache reserves `max_batch_size × max_seq_len` slots.
`EngineConfig` defaults to `max_batch_size=16` (direct `InferenceEngine(...)`
defaults to 1 when no config is passed). Sequence limits apply to prompt plus
output. Chunked prefill is disabled by default.

Pass `kv_tokens`, `page_size` and `token_budget` directly via `EngineConfig`
to `InferenceEngine.from_path(...)`, `InferenceEngine.from_model(...)`, or
`EngineLoop(model, config=...)`:

```python
from astrai.inference import EngineConfig, InferenceEngine

cfg = EngineConfig(
    max_batch_size=1,
    max_seq_len=4096,
    kv_tokens=16384,
    page_size=16,
)
with InferenceEngine.from_model(model, tokenizer, config=cfg) as engine:
    print(engine.generate(["Hello"], max_tokens=128)[0])
```

A finite `kv_tokens` selects paged allocation; `page_size > 1` enables prefix
reuse. `token_budget` caps the total prefill tokens in each scheduler step.
Decode tokens are scheduled separately. The frontend uses the injected core's sequence limit.

Automatic attention dispatch tries compatible CUDA, FlashAttention and Torch
implementations. Use `set_op("attention", "cuda")` for a soft default or
`op_backend(attention="cuda")` for a strict scope around engine construction.
The core captures that selection at construction and installs it in the worker.

For cache layout, scheduling, CUDA graphs and ownership, see
[inference internals](../developer/inference/README.md). Cache views are
`PrefillKVCache` and `DecodeKVCache`, defined on the model side in
[model/kv_cache.py](../../astrai/model/kv_cache.py).
For strict backend contracts, see [attention kernels](../developer/kernels/attention.md).

## BF16 Batch Invariance

Set `ASTRAI_BATCH_INVARIANT=1` before starting the native inference engine.
This selects strict `cuda_consistent` attention and uses cuBLASLt with BF16
reduced-precision reduction and split-K disabled. It requires CUDA BF16,
a GQA model with a supported head dimension, and the native attention extension.

The attention selection is local to the engine. PyTorch BLAS settings are
process-wide, including for colocated training. Training replay selects its
attention backend separately. For reproducible random sampling, pass the same
request seed and sampling arguments.

## Launching the Server

`scripts/tools/server.py` accepts every option as a CLI flag or from a YAML
config file (`--config serve.yaml`); explicit CLI flags override YAML values.
The YAML `server:` section mirrors the flags:

```yaml
server:
  host: 0.0.0.0
  port: 8000
  device: cuda
  dtype: bfloat16
  max_batch_size: 16
  max_seq_len: null
```

```bash
python scripts/tools/server.py --config serve.yaml
python scripts/tools/server.py --config serve.yaml --port 9000  # CLI wins
```

In Docker, `scripts/serve.sh` drives the same YAML (a `runtime:` section
controls ports/GPU/mounts); see
[Docker Serving](../developer/docker/serving.md).

## HTTP API

```
POST /v1/chat/completions   OpenAI
POST /v1/messages            Anthropic
GET  /health                 {"status":"ok","model_loaded":true}
GET  /stats                  scheduler statistics
```

### OpenAI

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":512}'
```

Response:
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1717000000,
  "model": "astrai",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}
}
```

Streaming SSE: `object: "chat.completion.chunk"` — starts with role delta, then token chunks, ends with finish chunk + usage stats, then `data: [DONE]`.

### Anthropic

```bash
curl -X POST http://localhost:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"astrai","system":"You are helpful.","messages":[{"role":"user","content":"Hello"}],"max_tokens":512}'
```

Supports `stop_sequences` and streaming via `event: content_block_delta`. Anthropic streams also end with the shared `data: [DONE]` sentinel after `event: message_stop`.

### Request Parameters

The HTTP protocols and direct engine API have distinct request models and defaults.

**OpenAI** (`ChatCompletionRequest`):

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | str | `"astrai"` | Model name returned in responses |
| `messages` | List[dict] | required | Chat messages (role, content) |
| `temperature` | Optional[float] | 1.0 | Sampling temperature (0.0-2.0) |
| `top_p` | Optional[float] | 1.0 | Nucleus threshold (0.0 exclusive to 1.0) |
| `top_k` | Optional[int] | 50 | Top-k count |
| `max_tokens` | Optional[int] | 2048 | Max generation length |
| `stream` | Optional[bool] | False | Stream output |
| `stop` | Optional[Union[str, List[str]]] | None | Stop sequences |
| `n` | Optional[int] | 1 | Accepted for API compatibility, **ignored** (always returns a single choice) |
| `presence_penalty` | Optional[float] | 0.0 | Accepted for API compatibility, **ignored** |
| `frequency_penalty` | Optional[float] | 0.0 | Frequency penalty (-2.0 to 2.0) |
| `logit_bias` | Optional[Dict[int, float]] | None | Accepted for API compatibility, **ignored** |
| `user` | Optional[str] | None | Accepted for API compatibility, **ignored** |
| `tools` | Optional[List[ToolDef]] | None | Tool definitions for function calling |
| `tool_choice` | Optional[Union[str, Dict[str, Any]]] | `"auto"` | Tool selection mode or explicit tool choice |

> `n`, `presence_penalty`, `logit_bias`, and `user` are validated by the request
> model but ignored by the server (a warning is logged when a non-default value
> is supplied).

**Anthropic** (`MessagesRequest`):

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | str | `"astrai"` | Model name returned in responses |
| `messages` | List[AnthropicMessage] | required | User/assistant messages |
| `system` | Optional[str] | None | System prompt |
| `max_tokens` | int | 1024 | Max generation length |
| `temperature` | Optional[float] | 1.0 | Sampling temperature (0.0-2.0) |
| `top_p` | Optional[float] | 1.0 | Nucleus threshold (0.0 exclusive to 1.0) |
| `top_k` | Optional[int] | 50 | Top-k count |
| `stream` | Optional[bool] | False | Stream output |
| `stop_sequences` | Optional[List[str]] | None | Stop sequences |

### SSE Streaming Format

**OpenAI** (`/v1/chat/completions`, `stream=true`):

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"astrai",
       "choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1717000000,"model":"astrai",
       "choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1717000000,"model":"astrai",
       "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1717000000,"model":"astrai",
       "choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}

data: [DONE]
```

The final usage event uses the same `chat.completion.chunk` envelope with an
empty `choices` array. Mid-stream engine aborts or rejections emit a
`{"error": {"message": ..., "type": "server_error", "code": ...}}` event
instead of a normal finish chunk. Anthropic streams emit an `error` event with
`api_error` or `overloaded_error` instead of `message_delta`/`message_stop`.

**Anthropic** (`/v1/messages`, `stream=true`):

```
event: message_start
data: {"type":"message_start","message":{"id":"msg_...","model":"astrai","role":"assistant",
       "content":[],"usage":{"input_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{...}}

event: message_stop
data: {"type":"message_stop"}

data: [DONE]
```

### Error Responses

The server returns standard HTTP status codes. Pydantic validation errors (e.g. missing required fields)
are handled automatically by FastAPI with 422 status. An uninitialized engine
returns 503. Other request-processing failures can still propagate as server errors;
these statuses are not an exhaustive error taxonomy:

| Status | Meaning |
|--------|---------|
| 200 | Success |
| 422 | Unprocessable entity (Pydantic validation) |
| 500 | Generation aborted, cancelled, or failed with an engine error |
| 503 | Service unavailable (model not loaded, engine not ready, or generation rejected) |

Error response body (503):

```json
{
    "detail": "Engine not initialized"
}
```

### Stats Endpoint

```
GET /stats
```

Example fields (additional timing statistics are also returned):

```json
{
    "total_tasks": 128,
    "total_tokens": 10240,
    "running": 3,
    "waiting_tasks": 2
}
```
