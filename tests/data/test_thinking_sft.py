"""Tests for CoT / thinking chat-template rendering, SFT masking, and DPO."""

import json
from copy import deepcopy

import pytest
from tokenizers import decoders

from astrai.config.preprocess_config import PipelineConfig
from astrai.dataset import DatasetFactory
from astrai.dataset.dataset import dpo_tokenize
from astrai.preprocessing.builder import SingleOutputMaskBuilder
from astrai.preprocessing.pipeline import Pipeline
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

    builder = SingleOutputMaskBuilder()
    built = builder.build_batch(records, config, thinking_tokenizer)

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
