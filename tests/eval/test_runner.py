import importlib.util
from pathlib import Path
from typing import Any, Dict, List

import pytest

from astrai.evaluation import (
    EvalCallbacks,
    EvaluationResult,
    GenerationEvalConfig,
    Metric,
    build_eval_parser,
    format_chat_prompt,
    load_jsonl,
    load_result,
    resolve_generation_config,
    run_generative_eval,
    split_thinking,
)
from astrai.evaluation.generate import SAMPLING_PRESETS
from astrai.evaluation.prepare import prepare_requests
from astrai.evaluation.score import summarize_generation_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
_REQ = ["--param_path", "./ckpt", "--data_path", "./data", "--output", "out.json"]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / "eval" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeTokenizer:
    def encode(self, text: str) -> List[int]:
        return list(range(len(text)))


class _FakeEngine:
    def __init__(self, responses: List[str]):
        self._responses = list(responses)
        self.tokenizer = _FakeTokenizer()
        self.shutdown_called = False

    def generate(self, prompts, *, stream=False, **kwargs):
        assert stream is False
        out, self._responses = (
            self._responses[: len(prompts)],
            self._responses[len(prompts) :],
        )
        return out

    def shutdown(self):
        self.shutdown_called = True


def _score_dummy(records, _stats, base_metadata):
    hits = sum(r["answer"] == "42" for r in records)
    return EvaluationResult(
        "dummy",
        len({r["index"] for r in records}),
        {"acc": Metric(hits / len(records), "ratio")},
        base_metadata,
    )


def test_generation_config_presets_overrides_and_validation():
    parser = build_eval_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])

    for mode in ("off", "on"):
        cfg = resolve_generation_config(parser.parse_args([*_REQ, "--thinking", mode]))
        assert cfg.enable_thinking is (mode == "on")
        assert cfg.temperature == SAMPLING_PRESETS[mode]["temperature"]
        assert cfg.top_p == SAMPLING_PRESETS[mode]["top_p"]
        assert cfg.top_k == SAMPLING_PRESETS[mode]["top_k"]

    custom = resolve_generation_config(
        parser.parse_args(
            [
                *_REQ,
                "--thinking",
                "on",
                "--temperature",
                "0.3",
                "--frequency_penalty",
                "0.2",
                "--thinking_budget",
                "1024",
                "--ensure_token_closure",
            ]
        )
    )
    kw = custom.engine_kwargs()
    assert (kw["temperature"], kw["frequency_penalty"], kw["thinking_budget"]) == (
        0.3,
        0.2,
        1024,
    )
    assert kw["ensure_token_closure"] is True

    for bad in (
        ["--max_tokens", "0"],
        ["--batch_size", "-1"],
        ["--limit", "0"],
        ["--thinking_budget", "-1"],
        ["--temperature", "-0.1"],
        ["--top_p", "0"],
        ["--top_k", "-1"],
    ):
        with pytest.raises(ValueError):
            resolve_generation_config(parser.parse_args([*_REQ, *bad]))


def test_format_chat_prompt_and_split_thinking():
    class GoodTok:
        def apply_chat_template(
            self, msgs, tokenize=False, add_generation_prompt=True, **kw
        ):
            return f"think={kw['enable_thinking']}"

    class LegacyTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "legacy"

    assert (
        format_chat_prompt(
            GoodTok(), [{"role": "user", "content": "hi"}], enable_thinking=True
        )
        == "think=True"
    )
    with pytest.raises(ValueError, match="enable_thinking"):
        format_chat_prompt(
            LegacyTok(), [{"role": "user", "content": "hi"}], enable_thinking=False
        )

    assert split_thinking("plain") == ("", "plain", True)
    assert split_thinking("<think>s1</think>\n42") == ("s1", "42", True)
    assert split_thinking("s1</think> 42") == ("s1", "42", True)
    assert split_thinking("<think>loop") == ("loop", "", False)
    assert split_thinking("loop", prefilled_think=True) == ("loop", "", False)

    stats = summarize_generation_stats(
        ["<think>a</think>42", "<think>trunc"], tokenizer=_FakeTokenizer()
    )
    assert stats["unclosed_think_ratio"] == pytest.approx(0.5)
    assert "avg_response_tokens" in stats


def test_runner_stages_callbacks_generate_only_and_score_only(tmp_path: Path):
    events: List[str] = []
    engine = _FakeEngine(
        [
            "<think>ok</think>42",
            "<think>loop",
            "<think>ok</think>42",
            "<think>no</think>7",
        ]
    )
    output = tmp_path / "dummy.json"
    cfg = GenerationEvalConfig(
        thinking="on",
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=64,
        max_seq_len=256,
        batch_size=2,
        num_samples=2,
    )
    res = run_generative_eval(
        param_path="unused",
        gen_cfg=cfg,
        load_items=lambda: [{"q": "q0"}, {"q": "q1"}],
        build_prompt=lambda item, _tok: item["q"],
        score_records=_score_dummy,
        output=output,
        engine_factory=lambda *a, **kw: engine,
        callbacks=EvalCallbacks(
            on_prepare=lambda reqs: events.append(f"prepare:{len(reqs)}"),
            on_batch=lambda rows: events.append(f"batch:{len(rows)}"),
            on_generate=lambda rows: events.append(f"generate:{len(rows)}"),
            on_score=lambda r, s: events.append(f"score:{s['unclosed_think_count']}"),
            on_report=lambda r: events.append(f"report:{r.task}"),
        ),
    )
    assert engine.shutdown_called and res is not None
    assert events == [
        "prepare:4",
        "batch:2",
        "batch:2",
        "generate:4",
        "score:1",
        "report:dummy",
    ]
    saved = output.with_suffix(".responses.jsonl")
    assert [r["think_closed"] for r in load_jsonl(saved)] == [True, False, True, True]
    assert load_result(output).metrics["unclosed_think_ratio"].value == pytest.approx(
        0.25
    )

    def _forbid(*_a, **_kw):
        raise AssertionError("should not be called")

    rescored = run_generative_eval(
        param_path="unused",
        gen_cfg=cfg,
        load_items=_forbid,
        build_prompt=_forbid,
        score_records=_score_dummy,
        output=tmp_path / "rescore.json",
        score_only=saved,
        engine_factory=_forbid,
    )
    assert rescored is not None and rescored.metrics["acc"].value == pytest.approx(0.5)

    gen_out = tmp_path / "gen_only.json"
    eng2 = _FakeEngine(["42"])
    assert (
        run_generative_eval(
            param_path="unused",
            gen_cfg=GenerationEvalConfig(max_tokens=64, max_seq_len=256, batch_size=2),
            load_items=lambda: [{"q": "q0"}],
            build_prompt=lambda item, _tok: item["q"],
            score_records=_forbid,
            output=gen_out,
            generate_only=True,
            engine_factory=lambda *a, **kw: eng2,
        )
        is None
    )
    assert eng2.shutdown_called and not gen_out.exists()
    assert len(load_jsonl(gen_out.with_suffix(".responses.jsonl"))) == 1

    with pytest.raises(ValueError, match="exceeds context budget"):
        prepare_requests(
            ["x" * 15],
            _FakeTokenizer(),
            lambda item, _tok: item,
            GenerationEvalConfig(max_tokens=10, max_seq_len=20),
            validate_context=True,
        )


def test_task_scripts_extraction_and_cli():
    gsm8k = _load_script("evaluate_gsm8k.py")
    assert gsm8k.extract_answer("steps\n#### 1,234", strict=True) == "1234"
    assert gsm8k.extract_answer(r"\boxed{$42.}", strict=True) == "42"
    closed = gsm8k.score_response(
        {
            "index": 0,
            "question": "q",
            "reference": "#### 42",
            "response": "<think>10</think>\n\\boxed{42}",
        }
    )
    unclosed = gsm8k.score_response(
        {
            "index": 1,
            "question": "q",
            "reference": "#### 42",
            "response": "<think>maybe 42...",
        }
    )
    assert closed["correct"]["strict_match"] is True
    assert unclosed["think_closed"] is False
    assert unclosed["correct"]["flexible_extract"] is False
    multi = gsm8k.summarize(
        [
            {**closed, "index": 0, "sample_index": 0},
            {**unclosed, "index": 0, "sample_index": 1},
        ],
        {},
    )
    assert multi.metrics["pass@2_strict_match"].value == pytest.approx(1.0)

    humaneval, mbpp = (
        _load_script("evaluate_humaneval.py"),
        _load_script("evaluate_mbpp.py"),
    )
    _, ans, _ = split_thinking(
        "<think>def foo(): return 0</think>\n```python\ndef foo():\n    return 1\n```"
    )
    assert "return 1" in humaneval.extract_code(ans, "foo")
    assert (
        mbpp.clean_completion(
            "<think>d</think>\n```python\ndef f(x):\n    return x\n```"
        )
        == "def f(x):\n    return x"
    )
    assert mbpp.clean_completion("<think>def f(x): pass") == ""

    he_gen = resolve_generation_config(
        humaneval.build_parser().parse_args(_REQ),
        direct_sampling_override=humaneval.CODE_SAMPLING_DEFAULTS,
    )
    assert (he_gen.thinking, he_gen.temperature, he_gen.max_tokens) == (
        "off",
        0.8,
        1024,
    )
