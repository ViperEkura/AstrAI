"""HumanEval benchmark built on the 4-stage generative evaluation pipeline."""

import argparse
import json
import os
import re
from typing import Any, Dict, List

from astrai.evaluation import (
    EvalCallbacks,
    build_eval_parser,
    format_chat_prompt,
    load_jsonl,
    render_table,
    resolve_generation_config,
    run_generative_eval,
    save_json,
    score_code_records,
)

HUMANEVAL_HF_DATASET = "openai/openai_humaneval"
CODE_SAMPLING_DEFAULTS = {"temperature": 0.8, "top_p": 0.95, "top_k": 50}
K_VALUES = (1, 10, 100)


def download(path: str) -> str:
    data_path = (
        os.path.join(path, "HumanEval.jsonl")
        if os.path.isdir(path) or not path.endswith(".jsonl")
        else path
    )
    if not os.path.exists(data_path):
        from datasets import load_dataset

        os.makedirs(os.path.dirname(data_path) or ".", exist_ok=True)
        print(f"Downloading HumanEval from HuggingFace ({HUMANEVAL_HF_DATASET}) ...")
        ds = load_dataset(HUMANEVAL_HF_DATASET, split="test")
        with open(data_path, "w", encoding="utf-8") as f:
            for item in ds:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return data_path


def extract_code(text: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|Python|py)?\s*\n(.*?)```", text, re.S)
    return next(
        (b for b in blocks if re.search(rf"def\s+{re.escape(entry_point)}\b", b)),
        blocks[0] if blocks else text,
    )


def humaneval_codes(rows: List[Dict[str, Any]], test_timeout: float):
    first = rows[0]
    entry = first["entry_point"]
    codes = []
    for row in rows:
        comp = (
            row["completion"]
            if "completion" in row
            else extract_code(row.get("answer", row["response"]), entry)
        )
        full_fn = re.search(rf"^def\s+{re.escape(entry)}\b", comp, re.MULTILINE)
        code = (
            first["prompt"]
            + ("    pass\n\n" if full_fn else "")
            + comp
            + "\n"
            + first["test"]
            + f"\ncheck({entry})\n"
        )
        codes.append((code, test_timeout))
    return first["request_id"], codes


def build_parser() -> argparse.ArgumentParser:
    p = build_eval_parser(
        "HumanEval benchmark",
        default_batch_size=64,
        default_num_samples=200,
    )
    p.add_argument("--test_workers", type=int, default=8)
    p.add_argument("--test_timeout", type=float, default=3.0)
    p.add_argument("--problems", type=int, nargs="+", default=None)
    p.add_argument(
        "--prompt_format", choices=["completion", "chat"], default="completion"
    )
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        gen_cfg = resolve_generation_config(
            args, direct_sampling_override=CODE_SAMPLING_DEFAULTS
        )
    except ValueError as exc:
        parser.error(str(exc))

    details: Dict[str, Any] = {}

    def load_items():
        problems = load_jsonl(download(args.data_path))
        if args.problems:
            problems = [problems[i] for i in args.problems if i < len(problems)]
        return problems[: args.limit] if args.limit is not None else problems

    def build_prompt(problem: Dict[str, Any], tokenizer: Any) -> str:
        prompt = problem["prompt"]
        if args.prompt_format != "chat":
            return prompt
        return format_chat_prompt(
            tokenizer,
            [
                {
                    "role": "user",
                    "content": "Complete the following Python function. Return the complete function and any necessary imports as Python code only.\n\n"
                    + prompt,
                }
            ],
            enable_thinking=gen_cfg.enable_thinking,
        )

    def score_records(records, _stats, base_metadata):
        result, scored = score_code_records(
            records,
            task="humaneval",
            codes_for=lambda rows: humaneval_codes(rows, args.test_timeout),
            k_values=K_VALUES,
            test_workers=args.test_workers,
            metadata={**vars(args), **base_metadata},
        )
        details.update(scored)
        return result

    run_generative_eval(
        param_path=args.param_path,
        gen_cfg=gen_cfg,
        load_items=load_items,
        build_prompt=build_prompt,
        extra_fields=lambda req, ans: {
            "request_id": req.item.get("task_id", req.item.get("request_id")),
            "entry_point": req.item["entry_point"],
            "prompt": req.item["prompt"],
            "test": req.item["test"],
            "completion": extract_code(ans, req.item["entry_point"]),
        },
        score_records=score_records,
        output=args.output,
        score_only=args.score_only,
        generate_only=args.generate_only,
        strip_thinking=(args.prompt_format == "chat"),
        callbacks=EvalCallbacks(
            on_score=lambda _r, _s: (
                args.output
                and save_json(args.output.replace(".json", "_details.json"), details)
            ),
            on_report=lambda res: print(render_table({"run": {res.task: res}})),
        ),
        desc="HumanEval batches",
    )


if __name__ == "__main__":
    main()
