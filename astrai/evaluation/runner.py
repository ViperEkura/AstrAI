"""Callback-driven orchestrator connecting prepare -> generate -> score -> report."""

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch

from astrai.evaluation.generate import GenerationEvalConfig, generate_requests
from astrai.evaluation.prepare import PreparedRequest, prepare_requests
from astrai.evaluation.report import (
    EvaluationResult,
    Metric,
    check_output,
    load_jsonl,
    save_result,
)
from astrai.evaluation.score import summarize_generation_stats
from astrai.inference import EngineConfig, InferenceEngine


@dataclass(frozen=True)
class EvalCallbacks:
    """Lifecycle hooks fired at each stage boundary of the evaluation pipeline."""

    on_prepare: Optional[Callable[[List[PreparedRequest]], None]] = None
    on_batch: Optional[Callable[[List[Dict[str, Any]]], None]] = None
    on_generate: Optional[Callable[[List[Dict[str, Any]]], None]] = None
    on_score: Optional[Callable[[EvaluationResult, Dict[str, Any]], None]] = None
    on_report: Optional[Callable[[EvaluationResult], None]] = None


def run_generative_eval(
    *,
    param_path: str,
    gen_cfg: GenerationEvalConfig,
    load_items: Callable[[], Sequence[Any]],
    build_prompt: Callable[[Any, Any], str],
    score_records: Callable[
        [List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]], EvaluationResult
    ],
    output: Optional[Union[str, Path]] = None,
    responses_path: Optional[Union[str, Path]] = None,
    score_only: Optional[Union[str, Path]] = None,
    generate_only: bool = False,
    strip_thinking: bool = True,
    validate_context: bool = False,
    extra_fields: Optional[Callable[[PreparedRequest, str], Dict[str, Any]]] = None,
    callbacks: Optional[EvalCallbacks] = None,
    engine_factory: Optional[Callable[..., Any]] = None,
    desc: str = "Generating",
) -> Optional[EvaluationResult]:
    """Run the 4-stage pipeline: prepare -> generate -> score -> report."""
    check_output(output)
    cb = callbacks or EvalCallbacks()
    tokenizer = None

    if score_only is not None:
        records = load_jsonl(score_only)
        if all("index" in r and "sample_index" in r for r in records):
            records.sort(key=lambda r: (r["index"], r["sample_index"]))
        base_metadata: Dict[str, Any] = {"source": str(score_only)}
    else:
        items = list(load_items())
        torch.manual_seed(gen_cfg.seed)
        cfg = EngineConfig(
            max_batch_size=gen_cfg.batch_size,
            max_seq_len=gen_cfg.max_seq_len,
        )
        if engine_factory is None:
            engine = InferenceEngine.from_path(param_path, config=cfg)
        else:
            engine = engine_factory(param_path, config=cfg)
        dump = (
            Path(responses_path)
            if responses_path is not None
            else (Path(output).with_suffix(".responses.jsonl") if output else None)
        )
        with contextlib.ExitStack() as stack:
            stack.callback(engine.shutdown)
            if hasattr(engine, "model") and hasattr(engine.model, "eval"):
                engine.model.eval()
            tokenizer = engine.tokenizer
            out_handle = None
            if dump is not None:
                dump.parent.mkdir(parents=True, exist_ok=True)
                out_handle = stack.enter_context(dump.open("w", encoding="utf-8"))

            def _on_batch(batch_records: List[Dict[str, Any]]) -> None:
                if out_handle is not None:
                    for row in batch_records:
                        out_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_handle.flush()
                if cb.on_batch is not None:
                    cb.on_batch(batch_records)

            requests = prepare_requests(
                items,
                tokenizer,
                build_prompt,
                gen_cfg,
                validate_context=validate_context,
                on_prepare=cb.on_prepare,
            )
            records = generate_requests(
                engine,
                requests,
                gen_cfg,
                strip_thinking=strip_thinking,
                extra_fields=extra_fields,
                on_batch=_on_batch,
                on_generate=cb.on_generate,
                desc=desc,
            )
        if generate_only:
            return None
        base_metadata = gen_cfg.to_metadata()

    stats = summarize_generation_stats(
        [row["response"] for row in records],
        tokenizer=tokenizer,
        prefilled_think=any(bool(row.get("prefilled_think")) for row in records),
    )
    result = score_records(records, stats, base_metadata)
    result.metrics.setdefault(
        "unclosed_think_ratio", Metric(stats["unclosed_think_ratio"], "ratio")
    )
    result.metadata.setdefault("generation_stats", stats)
    if cb.on_score is not None:
        cb.on_score(result, stats)
    if output is not None:
        save_result(output, result)
    if cb.on_report is not None:
        cb.on_report(result)
    return result
