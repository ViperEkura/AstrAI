# Quick Start

This guide walks you through installing AstrAI, downloading a model, running inference, preprocessing data, and launching your first training job.

## Prerequisites

- **Python 3.12+**
- **PyTorch 2.13.0** (the exact version pinned by AstrAI; CUDA 13.0 build recommended for GPU support)
- NVIDIA GPU with CUDA for training, `scripts/tools/generate.py`, generation evaluations, and demos. The HTTP server and direct-scoring evaluations can run on CPU where their CLI exposes a CPU device.

## 1. Install

```bash
git clone https://github.com/ViperEkura/AstrAI.git
cd AstrAI

# Mode 1: pure PyTorch backend (uses `uv pip` interchangeably with `pip`)
pip install -e .

# Mode 2 (optional): build CUDA kernels (fused attention, rotary embedding, FP8 GEMM)
# Install torch, setuptools and wheel into the active environment first (requires CUDA Toolkit):
# pip install "torch==2.13.0" setuptools wheel
# pip install --no-build-isolation -e .

# With dev dependencies (pytest, ruff)
# pip install -e ".[dev]"
```

Optional kernel build and backend selection are documented in
[CUDA kernels](developer/kernels/README.md).

## 2. Download Model Weights

Run the download script; files are saved to `params/`:

```bash
python scripts/demo/download.py
```

For another repository or destination:

```bash
python scripts/demo/download.py --repo-id <HF_REPO_ID> --local-dir ./my_model
```

Use the downloaded directory directly. File conventions and external checkpoint
imports are described in [HF files](developer/huggingface.md).

## 3. Run Inference

### Interactive Chat (Simplest)

```bash
python scripts/demo/stream_chat.py
# Or enable thinking and built-in demo tools:
python scripts/demo/stream_chat.py --enable-thinking --demo-tools
```

This starts a multi-turn interactive terminal session with streaming output,
TTFT/throughput stats, and slash commands (`/think on|off`, `/tools on|off`,
`/clear`, `/quit`). Pass `--raw` for plain single-turn continuation without a
chat template, or `--prompt "..."` for one-shot generation.

The demo defaults to a 4096-token total context and at most 2048 generated
tokens. Pass `--thinking-budget N` to cap `<think>` tokens and
`--frequency_penalty 0` to disable the default chat frequency penalty (`0.5`;
`0` in `--raw` mode).

### Start an HTTP Server

```bash
# Terminal 1: start server
python scripts/tools/server.py --param_path ./params --device cuda

# Terminal 2: query (OpenAI-compatible API)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":512}'
```

The server also supports the Anthropic API at `/v1/messages`. See [Inference Guide](guides/inference.md) for full API documentation.

### Batch Generation from a File

Create an input JSONL file (one JSON object per line):

```json
{"question": "What is machine learning?"}
{"question": "Explain gradient descent."}
```

```bash
python scripts/tools/generate.py \
    --param_path ./params \
    --input_json_file input.jsonl \
    --output_json_file output.jsonl
```

## 4. Preprocess Data

AstrAI uses a declarative JSON config to define the preprocessing pipeline. Create a config file for your training type:

### Pretraining (seq)

Input JSONL:
```json
{"text": "Artificial intelligence is..."}
```

Config (`pretrain.json`):
```json
{
    "input": {
        "sections": [{"field": "text", "action": "train"}]
    },
    "preprocessing": {"max_seq_len": 2048},
    "output": {"storage_format": "bin"}
}
```

For SFT, DPO and GRPO schemas, use the
[preprocessing guide](guides/preprocessing.md); their masks and record fields
are part of the data contract.

### Run Preprocessing

```bash
python scripts/tools/preprocess.py data/*.jsonl -o output/ -c pretrain.json
```

See [Preprocessing Guide](guides/preprocessing.md) for DPO/GRPO configs and all options.

## 5. Train

### Single GPU

```bash
python scripts/tools/train.py \
    --train_type=seq \
    --data_root_path=/path/to/dataset \
    --param_path=./params \
    --batch_per_device=4 \
    --grad_accum_steps=8 \
    --max_lr=1e-4 \
    --window_size=2048 \
    --ckpt_dir=./checkpoint \
    --dp_size=1 \
    --dp_mode=none
```

For multi-GPU launch settings, see [distributed training](guides/distributed.md).
For other objectives, precision settings and resume behavior, see
[training](guides/training.md). Run `python scripts/tools/train.py --help` for
all CLI options.

## 6. Evaluate

Generative benchmarks (`evaluate_gsm8k.py`, `evaluate_humaneval.py`,
`evaluate_mbpp.py`, `evaluate_ifeval.py`) share unified `--param_path`,
`--data_path`, `--output`, and `--thinking {on,off}` flags. MMLU downloads its
benchmark data through HuggingFace `datasets` (optional dependency):

```bash
pip install datasets
```

```bash
# GSM8K (math, direct or --thinking on)
python scripts/eval/evaluate_gsm8k.py \
    --param_path ./params --data_path ./gsm8k --output results/gsm8k.json

# HumanEval (code generation)
python scripts/eval/evaluate_humaneval.py \
    --param_path ./params --data_path ./humaneval.jsonl \
    --output results/humaneval.json --num_samples 20

# MMLU (knowledge, auto-downloads dataset)
python scripts/eval/evaluate_mmlu.py --param_path ./params --n_shot 5

# Perplexity on custom data
python scripts/eval/evaluate_ppl.py --param_path ./params --input_path data.jsonl --output_dir ppl_results/
```

See [Evaluation Guide](guides/evaluation.md) for all benchmarks.

## 7. Docker

Use the repository wrappers for image, device and volume configuration:
[Docker serving](developer/docker/serving.md) and
[Docker training](developer/docker/training.md).

## Next Steps

| Topic | Document |
|-------|----------|
| CLI parameters (train, server, generate, preprocess) | [CLI Reference](guides/params.md) |
| Preprocessing pipeline details | [Preprocessing Guide](guides/preprocessing.md) |
| Training loop, strategies, schedulers | [Training Guide](guides/training.md) |
| KV cache, continuous batching, HTTP API | [Inference Guide](guides/inference.md) |
| Evaluation benchmarks | [Evaluation Guide](guides/evaluation.md) |
| Multi-GPU DDP / FSDP | [Distributed Guide](guides/distributed.md) |
| System architecture | [Architecture](developer/architecture.md) |
| Data pipeline internals | [Data Flow](developer/dataflow.md) |
| YAML-driven containerized serving | [Docker Serving](developer/docker/serving.md) |
| YAML-driven containerized training | [Docker Training](developer/docker/training.md) |
