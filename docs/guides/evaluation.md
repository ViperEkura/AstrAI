# Evaluation

Run each task manually from the repository root. Task scripts own dataset
loading, prompt construction, task-specific extraction and scoring logic;
`astrai.evaluation` provides a four-stage generative runtime plus shared
scoring, log-likelihood and reporting helpers. There is no task registry, job
scheduler or checkpoint watcher.

## Architecture

```text
astrai/evaluation/
├── __init__.py   # Explicit public exports
├── runner.py     # EvalCallbacks and run_generative_eval orchestrator
├── prepare.py    # Stage 1: PreparedRequest, chat rendering, context checks, sample expansion
├── generate.py   # Stage 2: GenerationEvalConfig, build_eval_parser, batched inference
├── score.py      # Stage 3: split_thinking, pass@k, code sandbox, loglikelihood_batched
└── report.py     # Stage 4: Metric, EvaluationResult, JSON/JSONL I/O, comparison tables
```

Generative scripts (`evaluate_gsm8k.py`, `evaluate_ifeval.py`,
`evaluate_humaneval.py`, `evaluate_mbpp.py`) share `build_eval_parser`,
`resolve_generation_config`, and `run_generative_eval` with stage callbacks
(`EvalCallbacks`: `on_prepare`, `on_batch`, `on_generate`, `on_score`,
`on_report`):

```mermaid
flowchart TD
    CLI[Task script + build_eval_parser] --> S1[Stage 1: prepare_requests]
    S1 --> S2[Stage 2: generate_requests + split_thinking]
    S2 --> JSONL[Streamed .responses.jsonl]
    JSONL --> S3[Stage 3: task score_fn / score_code_records]
    SCORE_ONLY[--score_only PATH] --> S3
    S3 --> S4[Stage 4: report_result -> EvaluationResult JSON]
    S4 --> COLLECT[collect_results -> render_table]
```

| Helper | Contract |
|---|---|
| `run_generative_eval(...)` | Orchestrate prepare → generate → score → report, supporting `--generate_only` and `--score_only` |
| `build_eval_parser(...)` | Register shared required flags (`--param_path`, `--data_path`, `--output`) plus thinking/sampling/batching options |
| `resolve_generation_config(args)` | Apply mode-aware sampling defaults (`off`: greedy; `on`: `temp=0.6, top_p=0.95, top_k=20`) and validate ranges |
| `split_thinking(text, *, prefilled_think=False)` | Split `<think>...</think>` into `(think, answer, closed)` so scoring runs on `answer` only |
| `mean(values)` / `pass_at_k(n, correct, k)` | Unbiased pass@k estimator (`0 <= correct <= n`, `1 <= k <= n`) and finite mean |
| `score_code_records(...)` | Group completions by task, execute deduplicated code in a forked Linux worker pool, compute pass@k |
| `loglikelihood_batched(model, requests, device, max_model_len)` | Summed continuation log-probs over `(context_ids, continuation_ids)` pairs |
| `save_result` / `load_result` / `collect_results` / `render_table` | Validated summary JSON I/O and Markdown comparison tables |

## Results and reproducibility

Summary JSON files contain metrics, diagnostics, and configuration metadata (no
raw completions):

```json
{
  "task": "gsm8k",
  "num_samples": 1319,
  "metrics": {
    "strict_match": {"value": 0.72, "unit": "ratio"},
    "flexible_extract": {"value": 0.74, "unit": "ratio"}
  },
  "metadata": {
    "thinking": "on",
    "generation": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 1024},
    "generation_stats": {
      "count": 1319,
      "unclosed_think_count": 12,
      "unclosed_think_ratio": 0.0091
    }
  }
}
```

The numbers above illustrate the schema, not a measured model score.
`num_samples` counts evaluated items (weight analysis explicitly counts
tensors). Units are `ratio`, `count` and `number`; unavailable metrics use
`null`, never `NaN`.

Generated responses stream batch-by-batch into `<output_stem>.responses.jsonl`
(each line carries `index`, `sample_index`, `response`, `think`, `answer`,
`think_closed`, `prefilled_think`, plus task metadata). Sidecar detail files
are excluded by `collect_results`:

```python
from astrai.evaluation import collect_results, render_table

print(render_table(collect_results("results/new-run")))
```

Use consistent tag suffixes such as `mmlu_mid.json` and `gsm8k_mid.json` to
align rows under the `mid` tag.

## Task commands

Select a GPU explicitly when needed (for example `CUDA_VISIBLE_DEVICES=0`).
`--param_path` accepts a local AstrAI checkpoint directory. All four generative
scripts require `--param_path`, `--data_path`, and `--output`.

| Task | Entry point | Aggregation |
|---|---|---|
| GSM8K | `evaluate_gsm8k.py` | Strict and flexible numeric answer match on post-`</think>` answers |
| IFEval | `evaluate_ifeval.py` | Official strict/loose prompt and instruction accuracy |
| HumanEval | `evaluate_humaneval.py` | Mean pass@k over problems with at least `k` samples |
| MBPP | `evaluate_mbpp.py` | Mean pass@k with deduplicated code execution |
| MMLU | `evaluate_mmlu.py` | Question-weighted accuracy across subjects |
| HellaSwag | `evaluate_hellaswag.py` | Raw and character-normalized candidate log-prob ranking |
| PPL | `evaluate_ppl.py` | Token-weighted NLL and perplexity |
| ROUGE | `evaluate_rouge.py` | Per-pair precision/recall/F1 means |
| IFD | `evaluate_ifd.py` | Valid-record instruction-following difficulty statistics |
| Weights | `analyze_weights.py` | Tensor counts and component statistics |

```bash
# Generative benchmarks (explicit --thinking off|on; add --thinking_budget / --ensure_token_closure as needed)
python scripts/eval/evaluate_gsm8k.py --param_path ./params \
  --data_path ./gsm8k --thinking on --output results/new-run/gsm8k_mid.json
python scripts/eval/evaluate_ifeval.py --param_path ./params \
  --data_path ./ifeval.jsonl --thinking off --output results/new-run/ifeval_mid.json
python scripts/eval/evaluate_humaneval.py --param_path ./params \
  --data_path ./humaneval.jsonl --num_samples 20 --output results/new-run/humaneval_mid.json
python scripts/eval/evaluate_mbpp.py --param_path ./params \
  --data_path ./mbpp.jsonl --num_samples 20 --output results/new-run/mbpp_mid.json

# Log-likelihood benchmarks
python scripts/eval/evaluate_mmlu.py --param_path ./params \
  --output results/new-run/mmlu_mid.json
python scripts/eval/evaluate_hellaswag.py --param_path ./params \
  --output results/new-run/hellaswag_mid.json
```

Shared generative CLI flags (registered by `build_eval_parser`):

- `--thinking {on,off}`: sets `enable_thinking` in the chat template and selects
  default sampling presets (`off`: `temperature=0.0, top_p=1.0, top_k=0`; `on`:
  `temperature=0.6, top_p=0.95, top_k=20`, unless overridden by explicit flags).
- `--thinking_budget N` / `--ensure_token_closure`: cap `<think>` tokens and
  force closing `</think>` before cutoff.
- `--max_tokens` (default `1024`), `--max_seq_len` (default `4096`),
  `--batch_size`, `--num_samples`, `--frequency_penalty`, `--seed`, `--limit`.

GSM8K defaults to five seeded raw demonstrations (`--prompt_format raw`); pass
`--prompt_format chat` to evaluate with the chat template and `--thinking`.
MMLU defaults to raw five-shot prompts; HellaSwag uses zero-shot continuation
ranking. Do not compare scores across differing prompt, thinking, or sampling
settings.

Code execution (`evaluate_humaneval.py`, `evaluate_mbpp.py`) forks Linux worker
processes with a temporary directory, wall-clock and CPU limits, 16 MiB
per-file limit and 512 MiB additional virtual address space above the inherited
baseline. This is not a private-RSS limit or security sandbox; execution tasks
require Linux/WSL.

IFEval requires the official `instruction_following_eval` package; pass
`--verifier_path` when it is not on `PYTHONPATH`.

```bash
python scripts/eval/evaluate_ppl.py --param_path ./params \
  --input_path ./data.jsonl --output_dir results/new-ppl
python scripts/eval/evaluate_ifd.py --param_path ./params \
  --input_path ./sft.jsonl --output_dir results/new-ifd
python scripts/eval/evaluate_rouge.py --data_path ./pairs.jsonl \
  --output results/new-run/rouge_mid.json
python scripts/eval/analyze_weights.py --ckpt_dir ./params \
  --output results/new-run/weights_mid.json
```

ROUGE input rows contain `reference` and `candidate`. PPL defaults to the
`text` field; use `--token_level` to retain per-token details.

## Generating and rescoring separately

All four generative scripts (`evaluate_gsm8k.py`, `evaluate_ifeval.py`,
`evaluate_humaneval.py`, `evaluate_mbpp.py`) support two-stage execution via
`--generate_only` (write `.responses.jsonl` and stop) and `--score_only PATH`
(skip model loading and score a saved `.responses.jsonl`):

```bash
# Stage 1-2 only (GPU)
python scripts/eval/evaluate_humaneval.py --param_path ./params \
  --data_path ./humaneval.jsonl --generate_only \
  --output results/new-run/humaneval_mid.json

# Stage 3-4 only (CPU)
python scripts/eval/evaluate_humaneval.py --param_path ./params \
  --data_path ./humaneval.jsonl \
  --score_only results/new-run/humaneval_mid.responses.jsonl \
  --output results/replayed/humaneval_mid.json
```

MMLU and HellaSwag also accept `--score_only PATH` on their saved detail files
(`_details.jsonl` and `.details.json`).
