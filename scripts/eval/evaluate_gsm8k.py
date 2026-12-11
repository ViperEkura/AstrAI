"""GSM8K answer accuracy: raw 5-shot or explicit chat prompting."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from astrai.evaluation import (
    EvalCallbacks,
    EvaluationResult,
    Metric,
    build_eval_parser,
    format_chat_prompt,
    group_by_index,
    mean,
    pass_at_k,
    resolve_generation_config,
    run_generative_eval,
    split_thinking,
)

_NUMBER_PATTERN = r"(-?[$0-9.,]{2,})|(-?[0-9]+)"


def _normalize_number(value: str) -> str:
    return value.replace(",", "").replace("$", "").strip().removesuffix(".")


def _extract_last_boxed(text: str) -> Optional[str]:
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    depth = 0
    start = idx + len(marker)
    for pos in range(start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:pos].strip()
            depth -= 1
    return None


def extract_answer(text: str, strict: bool = True) -> Optional[str]:
    if not text:
        return None
    if strict:
        matches = list(re.finditer(r"####\s*(\-?[0-9\.\,]+)", text))
        if matches:
            return _normalize_number(matches[0].group(1))
        boxed = _extract_last_boxed(text)
        if boxed is not None:
            num_matches = list(re.finditer(_NUMBER_PATTERN, boxed))
            if num_matches:
                value = next(g for g in num_matches[-1].groups() if g is not None)
                return _normalize_number(value)
        return None
    strict_val = extract_answer(text, strict=True)
    if strict_val is not None:
        return strict_val
    matches = list(re.finditer(_NUMBER_PATTERN, text))
    if not matches:
        return None
    return _normalize_number(next(g for g in matches[-1].groups() if g is not None))


def build_prompt(
    question: str,
    examples: Sequence[Dict[str, Any]],
    tokenizer: Any,
    prompt_format: str,
    *,
    enable_thinking: bool = False,
) -> str:
    if prompt_format == "raw":
        return "\n\n".join(
            [f"Question: {ex['question']}\nAnswer: {ex['answer']}" for ex in examples]
            + [f"Question: {question}\nAnswer:"]
        )
    turns = []
    for ex in examples:
        turns.extend(
            [
                {"role": "user", "content": ex["question"]},
                {"role": "assistant", "content": ex["answer"]},
            ]
        )
    turns.append(
        {
            "role": "user",
            "content": question
            + "\nSolve step by step and end with #### followed by the final numeric answer.",
        }
    )
    return format_chat_prompt(tokenizer, turns, enable_thinking=enable_thinking)


def score_response(
    record: Dict[str, Any], *, prefilled_think: bool = False
) -> Dict[str, Any]:
    target = extract_answer(record["reference"], strict=True)
    if target is None:
        raise ValueError("GSM8K reference missing a #### numeric answer")
    think, answer, closed = split_thinking(
        record["response"],
        prefilled_think=bool(record.get("prefilled_think", prefilled_think)),
    )
    text = re.split(r"Question:|</s>|<\|im_end\|>", answer, maxsplit=1)[0]
    predictions = {
        name: extract_answer(text, strict)
        for name, strict in [("strict_match", True), ("flexible_extract", False)]
    }
    return {
        **record,
        "think": think,
        "answer": answer,
        "think_closed": closed,
        "target": target,
        "scored_text": text,
        "predictions": predictions,
        "correct": {key: value == target for key, value in predictions.items()},
    }


def summarize(
    records: Sequence[Dict[str, Any]], metadata: Dict[str, Any]
) -> EvaluationResult:
    keys = ("strict_match", "flexible_extract")
    groups = group_by_index(records)
    metrics: Dict[str, Metric] = {
        key: Metric(mean(row["correct"][key] for row in records), "ratio")
        for key in keys
    }
    if any(len(rows) > 1 for rows in groups):
        min_n = min(len(rows) for rows in groups)
        for key in keys:
            metrics[f"pass@{min_n}_{key}"] = Metric(
                mean(
                    pass_at_k(
                        len(rows), sum(bool(r["correct"][key]) for r in rows), min_n
                    )
                    for rows in groups
                ),
                "ratio",
            )
    return EvaluationResult(
        "gsm8k",
        len(groups),
        metrics,
        {
            **metadata,
            "total_samples": len(records),
            "effective_counts": {key: len(records) for key in keys},
        },
    )


def _load_splits(data_path: str, n_shot: int):
    data_dir = Path(data_path)
    data_dir.mkdir(parents=True, exist_ok=True)
    splits, hashes = {}, {}
    for split in ["train", "test"] if n_shot else ["test"]:
        path = data_dir / f"{split}.jsonl"
        if not path.exists():
            from datasets import load_dataset

            dataset = load_dataset("openai/gsm8k", "main", split=split)
            temp = path.with_suffix(".tmp")
            temp.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dataset),
                encoding="utf-8",
            )
            temp.replace(path)
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        splits[split] = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
    return splits, hashes


def build_parser() -> argparse.ArgumentParser:
    parser = build_eval_parser(__doc__, default_batch_size=8)
    parser.add_argument("--n_shot", type=int, default=5)
    parser.add_argument("--prompt_format", choices=["raw", "chat"], default="raw")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        gen_cfg = resolve_generation_config(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.n_shot < 0:
        parser.error("n_shot must be nonnegative")

    state: Dict[str, Any] = {"examples": [], "hashes": {}, "shot_indices": []}

    def load_items() -> List[Dict[str, Any]]:
        splits, hashes = _load_splits(args.data_path, args.n_shot)
        problems = splits["test"][: args.limit]
        if not problems or args.n_shot > len(splits.get("train", [])):
            parser.error("Empty test split or insufficient training demonstrations")
        shot_indices = random.Random(gen_cfg.seed).sample(
            range(len(splits.get("train", []))), args.n_shot
        )
        if any(extract_answer(row["answer"], strict=True) is None for row in problems):
            raise ValueError("GSM8K reference missing a #### numeric answer")
        state.update(
            examples=[splits["train"][i] for i in shot_indices],
            hashes=hashes,
            shot_indices=shot_indices,
        )
        return problems

    def score_records(records, _stats, base_metadata):
        scored = [score_response(row) for row in records]
        metadata = (
            base_metadata
            if args.score_only
            else {
                **vars(args),
                **base_metadata,
                "dataset": "openai/gsm8k",
                "subset": "main",
                "split": "test",
                "data_sha256": state["hashes"],
                "shot_indices": state["shot_indices"],
                "note": "Seeded fixed train demonstrations; not an exact lm-eval harness reproduction.",
            }
        )
        return summarize(scored, metadata)

    run_generative_eval(
        param_path=args.param_path,
        gen_cfg=gen_cfg,
        load_items=load_items,
        build_prompt=lambda item, tok: build_prompt(
            item["question"],
            state["examples"],
            tok,
            args.prompt_format,
            enable_thinking=gen_cfg.enable_thinking,
        ),
        extra_fields=lambda req, _ans: {
            "question": req.item["question"],
            "reference": req.item["answer"],
        },
        score_records=score_records,
        output=args.output,
        score_only=args.score_only,
        generate_only=args.generate_only,
        validate_context=True,
        callbacks=EvalCallbacks(
            on_report=lambda res: print(
                {key: metric.value for key, metric in res.metrics.items()}
            )
        ),
        desc="GSM8K batches",
    )


if __name__ == "__main__":
    main()
