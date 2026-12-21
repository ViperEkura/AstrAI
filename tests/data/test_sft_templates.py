"""Tests for thinking and tool-calling SFT preprocessing and chat-template masking."""

import json
import pickle
from copy import deepcopy
from types import SimpleNamespace

import pytest
from tokenizers import decoders

from astrai.config.preprocess_config import InputConfig, PipelineConfig
from astrai.data import DatasetFactory, dpo_tokenize, sft_collate_fn
from astrai.data.preprocess.builder import render_batch, render_item
from astrai.data.preprocess.pipeline import Pipeline
from astrai.inference.parsers import JsonToolParser
from astrai.inference.server.openai import ChatCompletionRequest, OpenAIResponseBuilder
from astrai.tokenize import AutoTokenizer, ChatTemplate
from astrai.tokenize.chat_template import strip_history_thinking_messages
from tests.support.tokenizers import build_test_tokenizer

START, END = "<|im_start|>", "<|im_end|>"
THINK_START, THINK_END = "<think>", "</think>"

THINKING_TEMPLATE = r"""{%- for message in messages -%}
{{- '<|im_start|>' + message['role'] + '\n' -}}
{%- if message['role'] == 'assistant' -%}
{%- generation -%}
{%- set think_on = enable_thinking if enable_thinking is defined else true -%}
{%- if think_on and message.get('reasoning_content') -%}
{{- '<think>\n' + message['reasoning_content'] + '\n</think>\n' -}}
{%- elif not think_on and loop.last -%}
{{- '<think>\n\n</think>\n' -}}
{%- endif -%}
{{- message.get('content') or '' -}}
{{- '<|im_end|>' -}}
{%- endgeneration -%}
{%- else -%}
{{- message.get('content') or '' -}}{{- '<|im_end|>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- endif -%}
"""


@pytest.fixture
def thinking_tokenizer():
    tokenizer = build_test_tokenizer(
        special_tokens=("<unk>", "<pad>", START, END, THINK_START, THINK_END),
        add_prefix_space=False,
        train_data=[chr(i) for i in range(256)]
        + ["user assistant step answer reason think math code hello world"],
        chat_template=THINKING_TEMPLATE,
    )
    tokenizer._tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def test_strip_history_thinking_keeps_current_turn_and_tool_steps():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "reasoning_content": "old-reason",
            "content": "<think>old-inline</think>\na1",
        },
        {"role": "user", "content": "q2"},
        {
            "role": "assistant",
            "reasoning_content": "step1-reason",
            "content": "call-tool",
        },
        {"role": "tool", "content": "tool-out"},
        {
            "role": "assistant",
            "reasoning_content": "step2-reason",
            "content": "<think>cur-inline</think>\na2",
        },
    ]
    snapshot = deepcopy(messages)
    cleaned = strip_history_thinking_messages(messages)

    assert messages == snapshot
    assert "reasoning_content" not in cleaned[2]
    assert cleaned[2]["content"] == "a1"
    assert cleaned[4]["reasoning_content"] == "step1-reason"
    assert cleaned[6]["reasoning_content"] == "step2-reason"
    assert cleaned[6]["content"] == "<think>cur-inline</think>\na2"


def test_hybrid_thinking_sft_and_history_stripping(thinking_tokenizer, tmp_path):
    config = PipelineConfig.from_dict(
        {
            "input": {
                "chat_template_mask": True,
                "enable_thinking": True,
                "strip_history_thinking": True,
                "sections": [
                    {"field": "messages", "action": "$role", "template": True}
                ],
            },
            "preprocessing": {
                "max_seq_len": 2048,
                "max_packed_len": 2048,
                "overflow": "truncate",
                "packing": "bfd",
            },
            "output": {
                "record_keys": ["sequence", "loss_mask", "seq_lengths"],
                "dtype": {"loss_mask": "bool"},
            },
        }
    )
    records = [
        {
            "messages": [
                {"role": "user", "content": "q1"},
                {
                    "role": "assistant",
                    "reasoning_content": "old-thought",
                    "content": "a1",
                },
                {"role": "user", "content": "q2"},
                {
                    "role": "assistant",
                    "reasoning_content": "new-thought",
                    "content": "a2",
                },
            ]
        },
        {
            "enable_thinking": False,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "reasoning_content": "ignored-when-off",
                    "content": "hello",
                },
            ],
        },
    ]

    built = render_batch(records, config, thinking_tokenizer)

    text0 = thinking_tokenizer.decode(built[0]["sequence"], skip_special_tokens=False)
    assert "old-thought" not in text0
    assert "new-thought" in text0
    supervised0 = thinking_tokenizer.decode(
        [t for t, m in zip(built[0]["sequence"], built[0]["loss_mask"]) if m],
        skip_special_tokens=False,
    )
    assert "new-thought" in supervised0
    assert "q1" not in supervised0 and "q2" not in supervised0

    text1 = thinking_tokenizer.decode(built[1]["sequence"], skip_special_tokens=False)
    assert "ignored-when-off" not in text1
    assert "<think>\n\n</think>\nhello" in text1

    thinking_tokenizer.save_pretrained(tmp_path / "tok")
    src = tmp_path / "sft.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "out"
    Pipeline(config, [str(src)], str(out), str(tmp_path / "tok")).run()
    ds = DatasetFactory.load("sft", str(out), window_size=2048)
    assert len(ds) == 1
    assert ds[0]["input_ids"].tolist() == built[0]["sequence"] + built[1]["sequence"]
    assert ds[0]["loss_mask"].tolist() == built[0]["loss_mask"] + built[1]["loss_mask"]


def test_dpo_tokenize_preserves_reasoning_and_thinking_mode(thinking_tokenizer):
    record = {
        "enable_thinking": True,
        "prompt": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "reasoning_content": "stale", "content": "a1"},
            {"role": "user", "content": "2+2?"},
        ],
        "chosen": {"reasoning_content": "good-step", "content": "4"},
        "rejected": [
            {"role": "assistant", "reasoning_content": "bad-step", "content": "5"}
        ],
    }
    out = dpo_tokenize(record, thinking_tokenizer, strip_history_thinking=True)
    assert out is not None

    ch_text = thinking_tokenizer.decode(out["chosen"], skip_special_tokens=False)
    re_text = thinking_tokenizer.decode(out["rejected"], skip_special_tokens=False)
    assert "stale" not in ch_text and "stale" not in re_text
    assert "good-step" in ch_text and "bad-step" in re_text

    ch_sup = thinking_tokenizer.decode(
        [t for t, m in zip(out["chosen"], out["chosen_mask"]) if m],
        skip_special_tokens=False,
    )
    assert "good-step" in ch_sup and "2+2?" not in ch_sup


# Test-only conversation template; production templates belong to checkpoints.
TOOL_TEMPLATE = r"""{%- if bos_token is defined and bos_token %}{{ bos_token }}{% endif -%}
{%- if tools is defined and tools -%}
{{- '<｜im▁start｜>system\nAvailable tools: ' + (tools | tojson) + '\nCall a tool with a JSON object containing name and arguments.\n<｜im▁end｜>' -}}
{%- endif -%}
{%- for message in messages -%}
{{- '<｜im▁start｜>' + message['role'] + '\n' -}}
{%- if message['role'] == 'assistant' -%}
{%- generation -%}
{{- message.get('content') or '' -}}
{%- for call in message.get('tool_calls') or [] -%}
{{- '\n' if message.get('content') or not loop.first else '' -}}
{{- {'name': call['function']['name'], 'arguments': call['function']['arguments']} | tojson -}}
{%- endfor -%}
{{- '<｜im▁end｜>' -}}
{%- endgeneration -%}
{%- elif message['role'] == 'tool' -%}
{# Resolve IDs in history; generated JSON does not need to invent call IDs. #}
{%- set matched = namespace(function=none) -%}
{%- for previous in messages[:loop.index0] -%}
{%- for call in previous.get('tool_calls') or [] -%}
{%- if call.get('id') and call['id'] == message.get('tool_call_id') -%}
{%- set matched.function = call['function'] -%}
{%- endif -%}
{%- endfor -%}
{%- endfor -%}
{%- if matched.function is none -%}
{{- raise_exception('Tool result must reference a preceding tool call ID') -}}
{%- endif -%}
{{- {'name': matched.function['name'], 'arguments': matched.function['arguments'], 'result': message.get('content') or ''} | tojson -}}
{{- '<｜im▁end｜>' -}}
{%- else -%}
{{- message.get('content') or '' -}}{{- '<｜im▁end｜>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<｜im▁start｜>assistant\n' -}}
{%- endif -%}
"""
START, END = "<｜im▁start｜>", "<｜im▁end｜>"


@pytest.fixture
def record():
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "user", "content": "北京现在天气怎么样？"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"北京"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": '{"temperature_c":18,"condition":"晴"}',
            },
            {"role": "assistant", "content": "北京现在晴，气温 18°C。"},
        ],
    }


@pytest.fixture
def config():
    return PipelineConfig.from_dict(
        {
            "input": {
                "chat_template_mask": True,
                "sections": [
                    {"field": "messages", "action": "$role", "template": True}
                ],
            },
            "preprocessing": {
                "max_seq_len": 8192,
                "max_packed_len": 8192,
                "overflow": "truncate",
                "packing": "bfd",
            },
            "output": {
                "record_keys": ["sequence", "loss_mask", "seq_lengths"],
                "dtype": {"loss_mask": "bool"},
            },
        }
    )


@pytest.fixture
def tokenizer():
    tokenizer = build_test_tokenizer(
        special_tokens=("<unk>", "<pad>", START, END),
        add_prefix_space=False,
        train_data=[chr(i) for i in range(256)]
        + ["北京现在天气怎么样？晴，气温 18°C。上海下雨谢谢不客气你好"],
        chat_template=TOOL_TEMPLATE,
    )
    tokenizer._tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def encode(tokenizer, record):
    return tokenizer.apply_chat_template(
        record["messages"],
        tools=record.get("tools", []),
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
    )


def test_full_conversation_mask_and_parser(tokenizer, record):
    original = deepcopy(record)
    encoded = encode(tokenizer, record)
    prompt = tokenizer.apply_chat_template(
        record["messages"],
        tools=record["tools"],
        add_generation_prompt=False,
        tokenize=False,
    )
    assert record == original
    assert prompt.count("Available tools:") == 1
    assert encoded["input_ids"] == tokenizer.encode(prompt, add_special_tokens=False)
    supervised = tokenizer.decode(
        [i for i, m in zip(encoded["input_ids"], encoded["assistant_masks"]) if m],
        skip_special_tokens=False,
    )
    call = json.dumps(
        {"name": "get_weather", "arguments": {"city": "北京"}}, ensure_ascii=False
    )
    assert supervised == call + END + "北京现在晴，气温 18°C。" + END
    parsed = JsonToolParser().parse_complete(call)
    assert parsed.content == ""
    assert parsed.tool_calls[0].name == "get_weather"
    assert json.loads(parsed.tool_calls[0].arguments) == {"city": "北京"}
    # A returned call can be sent back unchanged in the next API request.
    replay = deepcopy(record)
    replay["messages"][1] = {
        "role": "assistant",
        "content": parsed.content or None,
        "tool_calls": [
            {
                "id": parsed.tool_calls[0].id,
                "type": "function",
                "function": {
                    "name": parsed.tool_calls[0].name,
                    "arguments": parsed.tool_calls[0].arguments,
                },
            }
        ],
    }
    replay["messages"][2]["tool_call_id"] = parsed.tool_calls[0].id
    assert encode(tokenizer, replay) == encoded
    # Object and API JSON-string arguments have identical training tokens/masks.
    record["messages"][1]["tool_calls"][0]["function"]["arguments"] = {"city": "北京"}
    assert encode(tokenizer, record) == encoded


def test_parallel_calls_and_multiple_rounds(tokenizer, record):
    second = deepcopy(record["messages"][1]["tool_calls"][0])
    second["id"] = "call_2"
    second["function"]["arguments"] = {"city": "上海"}
    record["messages"][1]["tool_calls"].append(second)
    record["messages"].insert(
        3, {"role": "tool", "tool_call_id": "call_2", "content": "上海下雨"}
    )
    record["messages"].extend(
        [
            {"role": "user", "content": "谢谢"},
            {"role": "assistant", "content": "不客气"},
        ]
    )
    output = encode(tokenizer, record)
    text = tokenizer.decode(
        [i for i, m in zip(output["input_ids"], output["assistant_masks"]) if m],
        skip_special_tokens=False,
    )
    assert text.count(END) == 3
    assert '"city": "上海"' in text
    assert "上海下雨" not in text
    assert text.endswith("不客气" + END)
    rendered = tokenizer.apply_chat_template(record["messages"], tokenize=False)
    assert (
        '"name": "get_weather", "arguments": {"city": "上海"}, "result": "上海下雨"'
        in rendered
    )


def test_batch_and_template_save_reload(tokenizer, record, tmp_path):
    plain = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "Hello!"},
    ]
    conversations = [record["messages"], plain]
    kwargs = dict(add_generation_prompt=False, return_assistant_tokens_mask=True)
    batch = tokenizer.apply_chat_template(conversations, **kwargs)
    singles = [
        tokenizer.apply_chat_template(messages, **kwargs) for messages in conversations
    ]
    assert batch == {key: [s[key] for s in singles] for key in batch}
    tokenizer.save_pretrained(tmp_path)
    loaded = AutoTokenizer(tmp_path)
    assert loaded.apply_chat_template(conversations, **kwargs) == batch
    assert (
        pickle.loads(pickle.dumps(tokenizer)).apply_chat_template(
            conversations, **kwargs
        )
        == batch
    )


def test_pipeline_packing_preserves_supervision(tokenizer, record, config, tmp_path):
    records = [
        record,
        {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        },
    ]
    expected = [render_item(item, config, tokenizer) for item in records]
    assert render_batch(records, config, tokenizer) == expected
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    source = tmp_path / "data.jsonl"
    source.write_text("".join(json.dumps(item) + "\n" for item in records))
    output = tmp_path / "out"
    Pipeline(config, [str(source)], str(output), str(tmp_path / "tokenizer")).run()
    dataset = DatasetFactory.load("sft", str(output), window_size=8192)
    assert len(dataset) == 1
    sample = dataset[0]
    ids = expected[0]["sequence"] + expected[1]["sequence"]
    mask = expected[0]["loss_mask"] + expected[1]["loss_mask"]
    assert sample["input_ids"].tolist() == ids
    assert sample["loss_mask"].tolist() == mask
    assert sample["seq_lengths"].tolist() == [len(e["sequence"]) for e in expected]
    batch = sft_collate_fn([sample])
    labels = batch["target_ids"][0][batch["loss_mask"][0].bool()].tolist()
    assert labels == [i for i, m in zip(ids, mask) if m]


def test_serving_keeps_tool_history(tokenizer, record):
    request = ChatCompletionRequest(**record)
    prompt, _, _ = OpenAIResponseBuilder().prepare(
        request, SimpleNamespace(tokenizer=tokenizer)
    )
    expected = tokenizer.apply_chat_template(
        record["messages"], tools=record["tools"], tokenize=False
    )
    assert prompt == expected
    assert prompt.endswith(START + "assistant\n")


@pytest.mark.parametrize("arguments", ["{bad", "[]", [], None, "null"])
def test_reject_invalid_tool_arguments(tokenizer, record, arguments):
    record["messages"][1]["tool_calls"][0]["function"]["arguments"] = arguments
    with pytest.raises(ValueError, match="Tool arguments"):
        encode(tokenizer, record)


@pytest.mark.parametrize(
    "template",
    [
        "{% set x %}{% generation %}x{% endgeneration %}{% endset %}{{ x }}",
        "{% filter upper %}{% generation %}x{% endgeneration %}{% endfilter %}",
        "{% macro x() %}{% generation %}x{% endgeneration %}{% endmacro %}{{ x() }}",
        "{% generation %}{% generation %}x{% endgeneration %}{% endgeneration %}",
        "{% for x in messages recursive %}{% generation %}x{% endgeneration %}{% endfor %}",
    ],
)
def test_reject_buffered_generation_blocks(template):
    with pytest.raises(ValueError, match="buffered constructs"):
        ChatTemplate.from_string(template).render_with_spans([])


def test_spans_at_start_and_tracker_reset():
    template = ChatTemplate.from_string(
        "{% generation %}{{ messages[0]['content'] }}{% endgeneration %}tail"
    )
    with pytest.raises(Exception):
        template.render_with_spans([])
    assert template.render_with_spans([{"content": "你好"}]) == ("你好tail", [(0, 2)])
    assert template.render_with_spans([{"content": "ok"}]) == ("oktail", [(0, 2)])
    assert template.render([{"content": "ok"}]) == "oktail"


def test_reject_token_crossing_mask_boundary():
    tokenizer = build_test_tokenizer(
        add_prefix_space=False,
        train_data=["foobar"] * 20,
        chat_template="foo{% generation %}bar{% endgeneration %}",
    )
    assert len(tokenizer.encode("foobar", add_special_tokens=False)) == 1
    with pytest.raises(ValueError, match="crosses a generation boundary"):
        tokenizer.apply_chat_template([], return_assistant_tokens_mask=True)
    tokenizer.set_chat_template(
        "{% generation %}foo{% endgeneration %}{% generation %}bar{% endgeneration %}"
    )
    assert tokenizer.apply_chat_template([], return_assistant_tokens_mask=True)[
        "assistant_masks"
    ] == [1]


def test_no_generation_supervision_fails(tokenizer, record, config):
    tokenizer.set_chat_template("{{ messages | tojson }}")
    with pytest.raises(ValueError, match="no supervised tokens"):
        render_item(record, config, tokenizer)
    with pytest.raises(ValueError, match="tokenize=True"):
        tokenizer.apply_chat_template(
            record["messages"], tokenize=False, return_assistant_tokens_mask=True
        )


@pytest.mark.parametrize(
    "sections,sources",
    [
        (None, None),
        ([{"field": "messages", "action": "train", "template": True}], None),
        ([{"field": "messages", "action": "$role", "template": True}], {"chosen": {}}),
    ],
)
def test_invalid_mask_configuration(sections, sources):
    with pytest.raises(ValueError, match="chat_template_mask requires"):
        InputConfig(chat_template_mask=True, sections=sections, sources=sources)
