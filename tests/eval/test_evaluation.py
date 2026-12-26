"""Tests for evaluation scoring, reporting, and staged runner lifecycle."""

import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
import torch

from astrai.config import ModelConfig
from astrai.evaluation import (
    EvalCallbacks,
    EvaluationResult,
    GenerationEvalConfig,
    Metric,
    build_eval_parser,
    collect_results,
    format_chat_prompt,
    group_by_index,
    load_jsonl,
    load_result,
    loglikelihood_batched,
    mean,
    packed_sequence_logits,
    pass_at_k,
    render_table,
    resolve_generation_config,
    run_code_tests,
    run_generative_eval,
    save_result,
    score_results,
    split_thinking,
)
from astrai.evaluation.generate import SAMPLING_PRESETS, generate_requests
from astrai.evaluation.prepare import prepare_requests
from astrai.evaluation.report import summarize_code
from astrai.evaluation.score import summarize_generation_stats
from astrai.model import AutoRegressiveLM
from tests.support.models import TINY_CONFIG


def test_scores_and_pass_at_k():
    assert mean([True, False, True]) == pytest.approx(2 / 3)
    assert mean(iter([2, 4])) == 3
    for n in range(1, 15):
        for correct in range(n + 1):
            for k in range(1, n + 1):
                expected = 1 - math.comb(n - correct, k) / math.comb(n, k)
                assert pass_at_k(n, correct, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    "args",
    [(0, 0, 1), (2, 3, 1), (3, -1, 1), (3, 1, 0), (3, 1, 4), (3.0, 1, 1), (True, 0, 1)],
)
def test_pass_at_k_rejects_invalid_counts(args):
    with pytest.raises(ValueError):
        pass_at_k(*args)


def test_empty_denominators_and_nonfinite_values():
    for values in ([], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            mean(values)


@pytest.mark.parametrize(
    "value,unit",
    [
        (float("nan"), "number"),
        (float("inf"), "number"),
        (True, "count"),
        (1.5, "count"),
        (-1, "count"),
        (1.1, "ratio"),
        (0, "percent"),
    ],
)
def test_metric_rejects_invalid_values(value, unit):
    with pytest.raises(ValueError):
        Metric(value, unit)


def test_roundtrip_units_null_and_tables(tmp_path):
    result = EvaluationResult(
        "custom",
        10,
        {
            "accuracy": Metric(0.25, "ratio"),
            "passed": Metric(2, "count"),
            "ppl": Metric(12.5, "number"),
            "unavailable": Metric(None, "ratio"),
        },
        {"prompt": "中文", "effective_counts": {"accuracy": 8}},
    )
    path = tmp_path / "custom_mid.json"
    save_result(path, result)
    assert load_result(path) == result
    assert json.loads(path.read_text())["metrics"]["passed"] == {
        "value": 2,
        "unit": "count",
    }
    collected = collect_results(tmp_path)
    assert collected == {"mid": {"custom": result}}
    table = render_table(collected)
    assert "25.00%" in table and "| 2 |" in table and "12.5" in table and "—" in table
    save_result(path, result)
    assert not list(tmp_path.glob("*.tmp"))


def test_collect_filters_details_and_arbitrary_task_names(tmp_path):
    for task, tag in [("mbpp2", "base"), ("new_task", "mid")]:
        save_result(
            tmp_path / f"{task}_{tag}.json",
            EvaluationResult(task, 1, {"acc": Metric(1, "ratio")}),
        )
    (tmp_path / "new_task_mid.details.json").write_text("[]")
    assert set(collect_results(tmp_path)) == {"base", "mid"}
    assert set(collect_results(tmp_path, benchmarks=["mbpp2"])) == {"base"}
    assert set(collect_results(tmp_path, tags=["mid"])) == {"mid"}
    assert set(collect_results([tmp_path / "new_task_mid.json"])) == {"mid"}


def test_legacy_rejected_and_never_overwritten(tmp_path):
    path = tmp_path / "mmlu_old.json"
    old = '{"_overall": {"accuracy": 0.27}}'
    path.write_text(old)
    for read in (
        lambda: load_result(path),
        lambda: collect_results(tmp_path),
        lambda: save_result(path, EvaluationResult("mmlu", 1, {})),
    ):
        with pytest.raises(
            ValueError, match="mmlu_old.json.*unsupported result format"
        ):
            read()
    assert path.read_text() == old


def test_atomic_failure_preserves_original(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    result = EvaluationResult("test", 1, {"count": Metric(1, "count")})
    save_result(path, result)
    original = path.read_bytes()

    def fail_replace(*args):
        raise OSError("injected replace failure")

    monkeypatch.setattr("astrai.evaluation.report.os.replace", fail_replace)
    with pytest.raises(OSError):
        save_result(path, EvaluationResult("test", 2, {}))
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_validation_on_save_and_unit_conflicts(tmp_path):
    result = EvaluationResult("task", 1, {"score": Metric(0.5, "ratio")})
    result.metrics["score"].value = float("nan")
    with pytest.raises(ValueError):
        save_result(tmp_path / "invalid.json", result)
    with pytest.raises(ValueError, match="Conflicting units"):
        render_table(
            {
                "a": {
                    "task": EvaluationResult("task", 1, {"score": Metric(1, "count")})
                },
                "b": {
                    "task": EvaluationResult("task", 1, {"score": Metric(1, "ratio")})
                },
            }
        )


def test_loglikelihood_batched_maps_unscorable_to_neg_inf():
    engine = _FakeEngine(
        score_fn=lambda pairs: [-1.5 if len(p) == 2 else None for p, _c in pairs],
        max_seq_len=8,
    )
    scores = loglikelihood_batched(
        engine,
        [
            ([1, 2], [3, 4]),  # scorable -> -1.5
            ([1, 2, 3], [4]),  # engine returns None (e.g. KV full) -> -inf
            ([1, 2], []),  # empty continuation -> -inf
            ([], [5]),  # single token with no context -> -inf
        ],
        device="cpu",
        max_model_len=8,
    )
    assert scores[0] == pytest.approx(-1.5)
    assert scores[1] == -math.inf
    assert scores[2] == -math.inf
    assert scores[3] == -math.inf
    assert max(range(len(scores)), key=scores.__getitem__) == 0


def test_generate_requests_preserves_multiplicity_and_code_tests_dedup_execution(
    monkeypatch,
):
    class StubEngine(_FakeEngine):
        def __init__(self):
            super().__init__(
                generate_fn=lambda prompts: ["wrong"] * (len(prompts) - 1) + ["right"]
            )

    gen_cfg = GenerationEvalConfig(
        num_samples=10,
        batch_size=10,
        max_tokens=16,
        temperature=0.8,
        top_p=0.95,
        top_k=50,
    )
    reqs = prepare_requests(["p"], None, lambda item, _tok: item, gen_cfg)
    records = generate_requests(StubEngine(), reqs, gen_cfg)
    samples = [r["answer"] for r in records]
    assert len(samples) == 10
    assert samples.count("wrong") == 9 and samples.count("right") == 1

    executed = []

    class InlinePool:
        def __init__(self, max_workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, items):
            items = list(items)
            executed.extend(items)
            return [code == "right" for code, _ in items]

    monkeypatch.setattr("astrai.evaluation.score.ProcessPoolExecutor", InlinePool)
    results = run_code_tests(
        [{"id": "t1", "samples": samples}],
        lambda it: (it["id"], [(c, 1.0) for c in it["samples"]]),
        test_workers=2,
    )
    assert len(executed) == 2
    assert results == [("t1", 10, 1)]
    scored = score_results(results, (1, 10))
    assert scored["t1"]["pass@1"] == pytest.approx(0.1)
    assert scored["t1"]["pass@10"] == pytest.approx(1.0)


def test_mbpp_task_id_import_preservation_and_unbiased_denominator():
    mod = _load_script("evaluate_mbpp.py")

    cleaned = mod.clean_completion(
        "Here is the solution:\n```python\nimport math\nassert f(4) == 2\ndef f(x):\n    return math.sqrt(x)\n```"
    )
    assert cleaned.startswith("import math\ndef f(x):")
    assert "assert f(4)" not in cleaned

    class StubEngine(_FakeEngine):
        def __init__(self):
            super().__init__(
                ["", "def f(x): return x", "def f(x): return x"],
                tokenizer=SimpleNamespace(
                    apply_chat_template=lambda messages, **_: messages[0]["content"]
                ),
            )

    gen_cfg = GenerationEvalConfig(num_samples=3, batch_size=3)
    problem = {
        "task_id": 11,
        "text": "Return x",
        "code": "def f(x):\n    return x",
        "test_list": ["assert f(1) == 1"],
    }
    engine = StubEngine()
    reqs = prepare_requests(
        [problem],
        engine.tokenizer,
        lambda item, tok: mod.build_prompt(item, tok, enable_thinking=False),
        gen_cfg,
    )
    records = generate_requests(
        engine,
        reqs,
        gen_cfg,
        extra_fields=lambda req, ans: {
            "task_id": req.item["task_id"],
            "text": req.item["text"],
            "test_list": req.item["test_list"],
            "completion": mod.clean_completion(ans),
        },
    )
    groups = group_by_index(records)
    assert groups[0][0]["task_id"] == 11
    assert len(groups[0]) == 3

    task_id, codes = mod.mbpp_codes(groups[0], 3.0)
    assert task_id == 11
    assert len(codes) == 3
    assert "raise ValueError" in codes[0][0]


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
    def __init__(
        self,
        responses: List[str] = (),
        *,
        tokenizer=None,
        score_fn=None,
        generate_fn=None,
        max_seq_len: int = 8,
    ):
        self._responses = list(responses)
        self.tokenizer = _FakeTokenizer() if tokenizer is None else tokenizer
        self._score_fn = score_fn
        self._generate_fn = generate_fn
        self._max_seq_len = max_seq_len
        self.calls = []
        self.shutdown_called = False

    def score(self, pairs):
        self.calls.append(list(pairs))
        return self._score_fn(pairs)

    def generate(self, prompts, **kwargs):
        if self._generate_fn is not None:
            return self._generate_fn(prompts)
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
    sp = custom.to_sampling_params()
    assert (sp.temperature, sp.frequency_penalty, custom.thinking_budget) == (
        0.3,
        0.2,
        1024,
    )
    assert custom.ensure_token_closure is True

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


def test_generate_requests_continuous_batching_lpt_and_canonical_order(tmp_path: Path):
    submitted: List[str] = []
    seen_in_flight: List[int] = []

    class _ContinuousEngine:
        tokenizer = _FakeTokenizer()
        shutdown_called = False

        def generate_completed(self, prompts, *, max_in_flight=None, **kwargs):
            submitted.extend(prompts)
            seen_in_flight.append(max_in_flight)
            # Yield in reverse order to simulate short prompts finishing first.
            for pos in range(len(prompts) - 1, -1, -1):
                yield pos, f"<think>t</think>{prompts[pos]}"

        def shutdown(self):
            self.shutdown_called = True

    items = [{"q": "s"}, {"q": "longest_prompt"}, {"q": "mid_p"}]
    cfg = GenerationEvalConfig(
        thinking="on",
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=32,
        max_seq_len=128,
        batch_size=2,
        num_samples=2,
    )
    batches: List[int] = []
    output = tmp_path / "cb.json"
    engine = _ContinuousEngine()
    res = run_generative_eval(
        param_path="unused",
        gen_cfg=cfg,
        load_items=lambda: items,
        build_prompt=lambda item, _tok: item["q"],
        score_records=lambda recs, _s, meta: EvaluationResult(
            "cb",
            len(items),
            {"first_answer": Metric(float(recs[0]["answer"] == "s"), "ratio")},
            meta,
        ),
        output=output,
        engine_factory=lambda *a, **kw: engine,
        callbacks=EvalCallbacks(on_batch=lambda rows: batches.append(len(rows))),
    )
    assert res is not None and engine.shutdown_called
    # Longest prompts first, with num_samples for each prompt kept strictly adjacent.
    assert submitted == [
        "longest_prompt",
        "longest_prompt",
        "mid_p",
        "mid_p",
        "s",
        "s",
    ]
    assert seen_in_flight == [4]
    assert batches == [2, 2, 2]
    assert res.metrics["first_answer"].value == 1.0

    # score_only restores canonical (index, sample_index) order from out-of-order jsonl.
    saved = output.with_suffix(".responses.jsonl")
    seen_order: List[tuple] = []
    run_generative_eval(
        param_path="unused",
        gen_cfg=cfg,
        load_items=lambda: [],
        build_prompt=lambda *_: "",
        score_records=lambda recs, _s, meta: (
            seen_order.extend((r["index"], r["sample_index"]) for r in recs)
            or EvaluationResult("cb", len(items), {}, meta)
        ),
        output=tmp_path / "cb_rescore.json",
        score_only=saved,
    )
    assert seen_order == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]

    class _IncompleteEngine:
        def generate_completed(self, prompts, **_kw):
            yield 0, "only_one"

    reqs = prepare_requests(items[:2], _FakeTokenizer(), lambda x, _: x["q"], cfg)
    with pytest.raises(RuntimeError, match="incomplete"):
        generate_requests(_IncompleteEngine(), reqs, cfg)


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        ("gqa", {}),
        (
            "mla",
            {
                "attn_type": "mla",
                "kv_lora_rank": 16,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "head_dim": 16,
            },
        ),
        (
            "gdn",
            {
                "attn_type": "gdn",
                "gdn_num_key_heads": 2,
                "gdn_num_value_heads": 2,
                "gdn_key_head_dim": 8,
                "gdn_value_head_dim": 8,
                "gdn_conv_kernel_size": 4,
            },
        ),
    ],
)
def test_packed_sequence_logits_ppl_and_ifd_match_single_seq(
    name, overrides, monkeypatch
):
    torch.manual_seed(7)
    model = AutoRegressiveLM(ModelConfig(**TINY_CONFIG, **overrides)).eval()
    ppl_mod = _load_script("evaluate_ppl.py")
    ifd_mod = _load_script("evaluate_ifd.py")

    rows = [[1, 5, 9, 12, 3], [], [2, 7], [4, 8, 15, 19, 22, 25], [9]]
    packed, spans = packed_sequence_logits(model, rows, "cpu")
    assert packed is not None
    assert spans[1] == (5, 5)
    for r, (s, e) in zip(rows, spans):
        if not r:
            assert s == e
            continue
        with torch.inference_mode():
            single = model(torch.tensor([r], dtype=torch.long))["logits"][0]
        torch.testing.assert_close(packed[s:e], single, rtol=1e-5, atol=1e-5)

    # Empty-only batch returns (None, [(0, 0)]) and empty logprob lists.
    assert packed_sequence_logits(model, [[]], "cpu") == (None, [(0, 0)])
    assert ppl_mod._compute_batch(model, [[], [9]], "cpu") == [[], []]

    ppl_lps = ppl_mod._compute_batch(model, rows, "cpu")
    for r, got_lps in zip(rows, ppl_lps):
        if len(r) <= 1:
            assert got_lps == []
            continue
        with torch.inference_mode():
            single = model(torch.tensor([r], dtype=torch.long))["logits"][0]
        expected = (
            torch.nn.functional.log_softmax(single[:-1].float(), dim=-1)
            .gather(1, torch.tensor(r[1:], dtype=torch.long).unsqueeze(-1))
            .squeeze(-1)
            .tolist()
        )
        assert got_lps == pytest.approx(expected, abs=1e-5)

    pairs = [
        ([1, 5, 9], [12, 3, 7]),
        ([2, 7, 11, 14], [19]),
        ([4, 8], [15, 22, 25, 31]),
    ]
    got_ifd = ifd_mod._score_batch(
        pairs, model, "cpu", max_len=64, sentinel_ids=[2], per_token=True
    )
    for idx, (c, r) in enumerate(pairs):
        with torch.inference_mode():
            lc = model(torch.tensor([c + r], dtype=torch.long))["logits"][0]
            lu = model(torch.tensor([[2] + r], dtype=torch.long))["logits"][0]
        cond = torch.nn.functional.cross_entropy(
            lc[len(c) - 1 : len(c) + len(r) - 1], torch.tensor(r), reduction="none"
        )
        uncond = torch.nn.functional.cross_entropy(
            lu[: len(r)], torch.tensor(r), reduction="none"
        )
        assert got_ifd[idx]["L_cond"] == pytest.approx(cond.mean().item(), abs=2e-5)
        assert got_ifd[idx]["L_uncond"] == pytest.approx(uncond.mean().item(), abs=2e-5)

    # Sparse row_slices projection matches slicing full logits, and handles empty slices.
    slices = [(1, 4), (0, 0), (1, 2), (2, 5), (0, 0)]
    sparse, sparse_spans = packed_sequence_logits(model, rows, "cpu", row_slices=slices)
    assert sparse is not None
    for (fs, _fe), (lo, hi), (ss, se) in zip(spans, slices, sparse_spans):
        torch.testing.assert_close(
            sparse[ss:se], packed[fs + lo : fs + hi], rtol=1e-5, atol=1e-5
        )
    assert packed_sequence_logits(
        model, rows, "cpu", row_slices=[(0, 0)] * len(rows)
    ) == (None, [(0, 0)] * len(rows))
    with pytest.raises(ValueError, match="row_slices"):
        packed_sequence_logits(model, rows, "cpu", row_slices=[(0, 1)])

    # MMLU single-token choice_logprobs_batched and raw loglikelihood_batched use varlen.
    if "datasets" not in sys.modules:
        monkeypatch.setitem(
            sys.modules, "datasets", types.SimpleNamespace(load_dataset=None)
        )
    mmlu_mod = _load_script("evaluate_mmlu.py")

    class _LetterTok:
        def encode(self, text, add_special_tokens=False):
            return [{"A": 3, "B": 4, "C": 5, "D": 6}[text]]

    non_empty = [r for r in rows if r]
    mmlu_scores = mmlu_mod.choice_logprobs_batched(
        model, _LetterTok(), non_empty, "cpu", max_model_len=64
    )
    assert (
        mmlu_mod.choice_logprobs_batched(
            model, _LetterTok(), [], "cpu", max_model_len=64
        )
        == []
    )
    for r, got_dict in zip(non_empty, mmlu_scores):
        with torch.inference_mode():
            single = model(torch.tensor([r], dtype=torch.long))["logits"][0, -1]
        lps = torch.log_softmax(single.float(), dim=-1)
        for letter, tid in (("A", 3), ("B", 4), ("C", 5), ("D", 6)):
            assert got_dict[letter] == pytest.approx(lps[tid].item(), abs=1e-5)

    ll_scores = loglikelihood_batched(model, pairs + [([1, 2], [])], "cpu", 64)
    for idx, (c, r) in enumerate(pairs):
        with torch.inference_mode():
            lc = model(torch.tensor([c + r], dtype=torch.long))["logits"][0]
        expected_ll = (
            torch.nn.functional.log_softmax(
                lc[len(c) - 1 : len(c) + len(r) - 1].float(), dim=-1
            )
            .gather(1, torch.tensor(r).unsqueeze(-1))
            .sum()
            .item()
        )
        assert ll_scores[idx] == pytest.approx(expected_ll, abs=2e-5)
    assert ll_scores[-1] == -math.inf


def test_summarize_code_counts_zero_pass_when_pass_at_10_is_none():
    scored = score_results([("p0", 1, 0), ("p1", 1, 1), ("p2", 3, 0)], (1, 10))
    assert scored["p0"]["pass@10"] is None
    result = summarize_code("mbpp", scored, {})
    assert result.metrics["zero_pass"].value == 2
    assert result.metrics["strong_pass"].value == 1


def test_execute_one_survives_many_inherited_fds():
    import os

    from astrai.evaluation.score import _execute_one

    handles = []
    try:
        for _ in range(80):
            handles.append(os.open(os.devnull, os.O_RDONLY))
        assert _execute_one(("assert 1 + 1 == 2", 5.0)) is True
        assert _execute_one(("assert 1 + 1 == 3", 5.0)) is False
    finally:
        for fd in handles:
            os.close(fd)


def test_mmlu_apply_chat_thinking_modes():
    from scripts.eval import evaluate_mmlu

    calls = []

    class StubTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return f"thinking={kwargs.get('enable_thinking', 'default')}"

    tok = StubTokenizer()
    assert evaluate_mmlu.apply_chat(tok, "Q?", 0, None, "math") == "thinking=default"
    assert "enable_thinking" not in calls[-1][1]

    assert (
        evaluate_mmlu.apply_chat(tok, "Q?", 0, None, "math", enable_thinking=False)
        == "thinking=False"
    )
    assert calls[-1][1]["enable_thinking"] is False

    assert (
        evaluate_mmlu.apply_chat(tok, "Q?", 0, None, "math", enable_thinking=True)
        == "thinking=True"
    )
    assert calls[-1][1]["enable_thinking"] is True

