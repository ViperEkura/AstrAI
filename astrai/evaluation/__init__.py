"""Four-stage evaluation runtime: prepare -> generate -> score -> report."""

from astrai.evaluation.generate import (
    GenerationEvalConfig,
    build_eval_parser,
    resolve_generation_config,
)
from astrai.evaluation.prepare import PreparedRequest, format_chat_prompt
from astrai.evaluation.report import (
    EvaluationResult,
    Metric,
    check_output,
    collect_results,
    load_jsonl,
    load_result,
    render_table,
    save_json,
    save_result,
)
from astrai.evaluation.runner import EvalCallbacks, run_generative_eval
from astrai.evaluation.score import (
    causal_sequence_logits,
    group_by_index,
    loglikelihood_batched,
    mean,
    packed_sequence_logits,
    pass_at_k,
    run_code_tests,
    score_code_records,
    score_results,
    split_thinking,
)

__all__ = [
    "EvalCallbacks",
    "EvaluationResult",
    "GenerationEvalConfig",
    "Metric",
    "PreparedRequest",
    "build_eval_parser",
    "causal_sequence_logits",
    "check_output",
    "collect_results",
    "format_chat_prompt",
    "group_by_index",
    "load_jsonl",
    "load_result",
    "loglikelihood_batched",
    "packed_sequence_logits",
    "mean",
    "pass_at_k",
    "render_table",
    "resolve_generation_config",
    "run_code_tests",
    "run_generative_eval",
    "save_json",
    "save_result",
    "score_code_records",
    "score_results",
    "split_thinking",
]
