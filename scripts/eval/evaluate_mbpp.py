"""MBPP benchmark — Mostly Basic Python Problems (chat zero-shot protocol)."""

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
    split_thinking,
)

MBPP_HF_DATASET = "google-research-datasets/mbpp"
CODE_SAMPLING_DEFAULTS = {"temperature": 0.8, "top_p": 0.95, "top_k": 50}
K_VALUES = (1, 10)
STOP_SEQUENCES = ["\nclass ", "\n# ", "\nif __name__", "\nprint(", "\n\n\n"]


def download(path: str = "./mbpp/mbpp_test.jsonl") -> str:
    test_path = (
        path
        if path.endswith(".jsonl") and not os.path.isdir(path)
        else os.path.join(path, "mbpp_test.jsonl")
    )
    if not os.path.exists(test_path):
        from datasets import load_dataset

        os.makedirs(os.path.dirname(test_path) or ".", exist_ok=True)
        print(f"Downloading MBPP from HuggingFace ({MBPP_HF_DATASET}) ...")
        test = load_dataset(MBPP_HF_DATASET, "full", split="test")
        with open(test_path, "w", encoding="utf-8") as f:
            for item in test:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return test_path


def build_prompt(problem: Dict, tokenizer, *, enable_thinking: bool = False) -> str:
    sig = next(
        (
            line
            for line in problem.get("code", "").splitlines()
            if line.lstrip().startswith("def ")
        ),
        "",
    )
    content = (
        f"{problem['text']}\n\nYour code should pass these tests:\n"
        + "\n".join(problem["test_list"])
        + (
            f"\n\nImplement a function with exactly this signature:\n{sig}"
            if sig
            else ""
        )
    )
    return format_chat_prompt(
        tokenizer,
        [{"role": "user", "content": content}],
        enable_thinking=enable_thinking,
    )


def clean_completion(raw: str, *, prefilled_think: bool = False) -> str:
    _, answer, _ = split_thinking(raw, prefilled_think=prefilled_think)
    for stop in STOP_SEQUENCES:
        idx = answer.find(stop)
        if idx != -1:
            answer = answer[:idx]
    t = answer.strip()
    blocks = re.findall(r"```(?:[a-zA-Z]*\n)?(.*?)```", t, re.S)
    if blocks:
        t = next((b for b in blocks if re.search(r"^def\s+", b, re.M)), blocks[0])
    else:
        t = re.sub(r"^```[a-zA-Z]*\s*\n?", "", t)
    def_match = re.search(r"^def\s+", t, re.M)
    if def_match is not None:
        imports = [
            line
            for line in t[: def_match.start()].splitlines()
            if re.match(r"^(?:import\s+|from\s+\S+\s+import\s+)", line)
        ]
        body = t[def_match.start() :]
        t = ("\n".join(imports) + "\n" + body) if imports else body
    return t.strip()


def mbpp_codes(rows: List[Dict[str, Any]], test_timeout: float):
    first = rows[0]
    tests = "\n".join(first["test_list"])
    setup = first.get("test_setup_code", "")
    prefix = setup + "\n" if setup else ""
    codes = []
    for row in rows:
        comp = (
            row["completion"]
            if "completion" in row
            else clean_completion(
                row["response"], prefilled_think=bool(row.get("prefilled_think"))
            )
        )
        codes.append(
            (
                (prefix + comp + "\n" + tests)
                if comp.strip()
                else "raise ValueError('empty completion')",
                test_timeout,
            )
        )
    return first.get("task_id", first.get("request_id")), codes


def build_parser() -> argparse.ArgumentParser:
    p = build_eval_parser(
        "MBPP benchmark (chat zero-shot)",
        default_batch_size=64,
        default_num_samples=20,
    )
    p.add_argument("--test_workers", type=int, default=8)
    p.add_argument("--test_timeout", type=float, default=3.0)
    p.add_argument("--problems", type=int, nargs="+", default=None)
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

    def score_records(records, _stats, base_metadata):
        result, scored = score_code_records(
            records,
            task="mbpp",
            codes_for=lambda rows: mbpp_codes(rows, args.test_timeout),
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
        build_prompt=lambda problem, tok: build_prompt(
            problem, tok, enable_thinking=gen_cfg.enable_thinking
        ),
        extra_fields=lambda req, ans: {
            "task_id": req.item.get("task_id", req.item.get("request_id")),
            "text": req.item["text"],
            "test_list": req.item["test_list"],
            "test_setup_code": req.item.get("test_setup_code", ""),
            "completion": clean_completion(ans),
        },
        score_records=score_records,
        output=args.output,
        score_only=args.score_only,
        generate_only=args.generate_only,
        callbacks=EvalCallbacks(
            on_score=lambda _r, _s: (
                args.output
                and save_json(args.output.replace(".json", "_details.json"), details)
            ),
            on_report=lambda res: print(render_table({"run": {res.task: res}})),
        ),
        desc="MBPP batches",
    )


if __name__ == "__main__":
    main()
