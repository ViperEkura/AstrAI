import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from astrai.evaluation import (
    EvaluationResult,
    GenerationEvalConfig,
    Metric,
    collect_results,
    group_by_index,
    load_result,
    loglikelihood_batched,
    mean,
    pass_at_k,
    render_table,
    run_code_tests,
    save_result,
    score_results,
)
from astrai.evaluation.generate import generate_requests
from astrai.evaluation.prepare import prepare_requests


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
    class StubEngine:
        _max_seq_len = 8

        def __init__(self):
            self.calls = []

        def score(self, prompts, conts):
            self.calls.append((prompts, conts))
            return [-1.5 if len(p) == 2 else None for p in prompts]

    engine = StubEngine()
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
    class StubEngine:
        def generate(self, prompts, **kwargs):
            return ["wrong"] * (len(prompts) - 1) + ["right"]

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
    spec = importlib.util.spec_from_file_location(
        "evaluate_mbpp_mod", Path("scripts/eval/evaluate_mbpp.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_mbpp_mod"] = mod
    spec.loader.exec_module(mod)

    cleaned = mod.clean_completion(
        "Here is the solution:\n```python\nimport math\nassert f(4) == 2\n"
        "def f(x):\n    return math.sqrt(x)\n```"
    )
    assert cleaned.startswith("import math\ndef f(x):")
    assert "assert f(4)" not in cleaned

    class StubTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

    class StubEngine:
        tokenizer = StubTokenizer()

        def generate(self, prompt, **kwargs):
            return ["", "def f(x): return x", "def f(x): return x"]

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


def test_summarize_code_counts_zero_pass_when_n_lt_10():
    from astrai.evaluation.report import summarize_code

    scored = score_results(
        [("p0", 4, 0), ("p1", 4, 2), ("p2", 4, 0)],
        k_values=(1, 10),
    )
    assert scored["p0"]["pass@10"] is None
    result = summarize_code("mbpp", scored, {})
    assert result.metrics["zero_pass"].value == 2
    assert result.metrics["strong_pass"].value == 1
