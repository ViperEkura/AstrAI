"""Generate IFEval answers and score every constraint with Google's verifier."""

import argparse
import dataclasses
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

from astrai.evaluation import (
    EvalCallbacks,
    EvaluationResult,
    Metric,
    build_eval_parser,
    format_chat_prompt,
    resolve_generation_config,
    run_generative_eval,
    save_json,
    split_thinking,
)


def score_responses(problems, responses, verifier):
    results, summary = {}, {}
    for mode in ("strict", "loose"):
        check = getattr(verifier, f"test_instruction_following_{mode}")
        scored = [check(problem, responses) for problem in problems]
        flags = [flag for row in scored for flag in row.follow_instruction_list]
        passed = sum(row.follow_all_instructions for row in scored)
        results[mode] = [dataclasses.asdict(row) for row in scored]
        summary[mode] = {
            "prompt_correct": passed,
            "prompt_total": len(scored),
            "prompt_accuracy": passed / len(scored),
            "instruction_correct": sum(flags),
            "instruction_total": len(flags),
            "instruction_accuracy": sum(flags) / len(flags),
        }
    return {"_summary": summary, "results": results}


def summarize(scored: Dict[str, Any], metadata: Dict[str, Any]) -> EvaluationResult:
    summary = scored["_summary"]
    return EvaluationResult(
        "ifeval",
        summary["strict"]["prompt_total"],
        {
            f"{mode}_{level}_acc": Metric(summary[mode][f"{level}_accuracy"], "ratio")
            for mode in ("strict", "loose")
            for level in ("prompt", "instruction")
        },
        {
            **metadata,
            "effective_counts": {
                f"{mode}_{level}_acc": summary[mode][f"{level}_total"]
                for mode in ("strict", "loose")
                for level in ("prompt", "instruction")
            },
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = build_eval_parser(
        __doc__,
        default_max_tokens=1536,
        default_max_seq_len=2048,
        default_batch_size=8,
    )
    parser.add_argument(
        "--verifier_path",
        help="Parent of the official instruction_following_eval package",
    )
    parser.add_argument("--dump_responses")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        gen_cfg = resolve_generation_config(args)
    except ValueError as exc:
        parser.error(str(exc))
    if gen_cfg.num_samples != 1:
        parser.error("IFEval reports one response per prompt; num_samples must be 1")
    if args.verifier_path:
        sys.path.insert(0, args.verifier_path)
    verifier = importlib.import_module("instruction_following_eval.evaluation_lib")

    path = Path(args.data_path)
    if path.is_dir():
        path = path / "input_data.jsonl"
    if not path.exists():
        from datasets import load_dataset

        path.parent.mkdir(parents=True, exist_ok=True)
        dataset = load_dataset("google/IFEval", split="train")
        path.write_text("".join(json.dumps(row) + "\n" for row in dataset))
    problems = verifier.read_prompt_list(str(path))
    if args.limit:
        problems = problems[: args.limit]
    if not problems:
        parser.error("No IFEval prompts loaded")
    if not args.generate_only:
        verifier.test_instruction_following_strict(
            problems[0], {problems[0].prompt: "test"}
        )

    scored_payload: Dict[str, Any] = {}

    def score_records(records, _stats, base_metadata):
        responses = {}
        for row in records:
            answer = (
                row["answer"]
                if "answer" in row
                else split_thinking(
                    row["response"], prefilled_think=bool(row.get("prefilled_think"))
                )[1]
            )
            responses[row["prompt"]] = answer
        if len(responses) != len(records):
            raise ValueError("Duplicate saved IFEval prompts")
        selected = [p for p in problems if p.prompt in responses]
        if len(selected) != len(responses) or not selected:
            raise ValueError("Saved responses do not match the selected IFEval prompts")
        scored = score_responses(selected, responses, verifier)
        scored_payload.update(scored)
        metadata = base_metadata if args.score_only else {**vars(args), **base_metadata}
        return summarize(scored, metadata)

    run_generative_eval(
        param_path=args.param_path,
        gen_cfg=gen_cfg,
        load_items=lambda: problems,
        build_prompt=lambda problem, tok: format_chat_prompt(
            tok,
            [{"role": "user", "content": problem.prompt}],
            enable_thinking=gen_cfg.enable_thinking,
        ),
        extra_fields=lambda req, _ans: {
            "key": req.item.key,
            "prompt": req.item.prompt,
        },
        score_records=score_records,
        output=args.output,
        responses_path=args.dump_responses,
        score_only=args.score_only,
        generate_only=args.generate_only,
        callbacks=EvalCallbacks(
            on_score=lambda _res, _stats: save_json(
                str(Path(args.output).with_suffix(".details.json")),
                scored_payload["results"],
            ),
            on_report=lambda _res: print(
                json.dumps(scored_payload["_summary"], indent=2)
            ),
        ),
        desc="IFEval batches",
    )


if __name__ == "__main__":
    main()
