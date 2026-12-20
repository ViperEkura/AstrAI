"""Stage 2 (generate): generation config, CLI builder, and batched inference."""

import argparse
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from tqdm import tqdm

from astrai.evaluation.prepare import PreparedRequest
from astrai.evaluation.score import split_thinking
from astrai.inference.types import SamplingParams

SAMPLING_PRESETS: Dict[str, Dict[str, Any]] = {
    "off": {"temperature": 0.0, "top_p": 1.0, "top_k": 0},
    "on": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
}


@dataclass(frozen=True)
class GenerationEvalConfig:
    thinking: str = "off"
    thinking_budget: Optional[int] = None
    ensure_token_closure: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    frequency_penalty: float = 0.0
    max_tokens: int = 1024
    max_seq_len: int = 4096
    batch_size: int = 32
    num_samples: int = 1
    seed: int = 3407

    @property
    def enable_thinking(self) -> bool:
        return self.thinking == "on"

    def to_sampling_params(self) -> SamplingParams:
        return SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            frequency_penalty=self.frequency_penalty,
        )

    def to_metadata(self) -> Dict[str, Any]:
        return {**asdict(self), "do_sample": self.temperature > 0}


def build_eval_parser(
    description: Optional[str] = None,
    *,
    default_thinking: str = "off",
    default_max_tokens: int = 1024,
    default_max_seq_len: int = 4096,
    default_batch_size: int = 32,
    default_num_samples: int = 1,
    default_seed: int = 3407,
) -> argparse.ArgumentParser:
    """Build the standard CLI parser shared by all generative evaluation scripts."""
    if default_thinking not in SAMPLING_PRESETS:
        raise ValueError("default_thinking must be 'on' or 'off'")
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--param_path", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--generate_only", action="store_true")
    p.add_argument("--score_only", type=str, default=None)
    p.add_argument("--thinking", choices=("on", "off"), default=default_thinking)
    p.add_argument("--thinking_budget", type=int, default=None)
    p.add_argument("--ensure_token_closure", action="store_true")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--frequency_penalty", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=default_max_tokens)
    p.add_argument("--max_seq_len", type=int, default=default_max_seq_len)
    p.add_argument("--batch_size", type=int, default=default_batch_size)
    p.add_argument("--num_samples", type=int, default=default_num_samples)
    p.add_argument("--seed", type=int, default=default_seed)
    return p


def resolve_generation_config(
    args: argparse.Namespace,
    *,
    direct_sampling_override: Optional[Mapping[str, Any]] = None,
) -> GenerationEvalConfig:
    """Resolve mode-aware sampling defaults and validate generation arguments."""
    if args.thinking not in SAMPLING_PRESETS:
        raise ValueError(f"Unsupported thinking mode: {args.thinking!r}")
    preset = (
        SAMPLING_PRESETS["on"]
        if args.thinking == "on"
        else (direct_sampling_override or SAMPLING_PRESETS["off"])
    )
    temperature = float(
        preset["temperature"] if args.temperature is None else args.temperature
    )
    top_p = float(preset["top_p"] if args.top_p is None else args.top_p)
    top_k = int(preset["top_k"] if args.top_k is None else args.top_k)

    limit = getattr(args, "limit", None)
    checks = (
        (args.max_tokens > 0 and args.max_seq_len > 0, "max_tokens/max_seq_len > 0"),
        (args.batch_size > 0 and args.num_samples > 0, "batch_size/num_samples > 0"),
        (limit is None or limit > 0, "limit must be positive"),
        (
            args.thinking_budget is None or args.thinking_budget >= 0,
            "thinking_budget >= 0",
        ),
        (temperature >= 0 and top_k >= 0 and 0 < top_p <= 1, "invalid sampling params"),
    )
    for ok, msg in checks:
        if not ok:
            raise ValueError(msg)

    return GenerationEvalConfig(
        thinking=args.thinking,
        thinking_budget=args.thinking_budget,
        ensure_token_closure=bool(args.ensure_token_closure),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        frequency_penalty=float(args.frequency_penalty),
        max_tokens=args.max_tokens,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        seed=args.seed,
    )


def _build_record(
    req: PreparedRequest,
    resp: str,
    *,
    strip_thinking: bool,
    extra_fields: Optional[Callable[[PreparedRequest, str], Dict[str, Any]]],
) -> Dict[str, Any]:
    think, answer, closed = (
        split_thinking(resp, prefilled_think=req.prefilled_think)
        if strip_thinking
        else ("", resp, True)
    )
    row: Dict[str, Any] = {
        "index": req.index,
        "sample_index": req.sample_index,
        "response": resp,
        "think": think,
        "answer": answer,
        "think_closed": closed,
        "prefilled_think": req.prefilled_think,
    }
    if extra_fields is not None:
        row.update(extra_fields(req, answer))
    return row


def generate_requests(
    engine: Any,
    requests: Sequence[PreparedRequest],
    gen_cfg: GenerationEvalConfig,
    *,
    strip_thinking: bool = True,
    extra_fields: Optional[Callable[[PreparedRequest, str], Dict[str, Any]]] = None,
    on_batch: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    on_generate: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    desc: str = "Generating",
) -> List[Dict[str, Any]]:
    """Run continuous-batching generation, strip ``<think>``, and fire callbacks."""
    sampling = gen_cfg.to_sampling_params()
    if requests and hasattr(engine, "generate_completed"):
        # Schedule longest prompts first to minimize tail bubbles while keeping
        # samples of the same prompt adjacent for KV prefix-cache reuse.
        order = sorted(
            range(len(requests)),
            key=lambda i: (
                -len(requests[i].prompt),
                requests[i].index,
                requests[i].sample_index,
            ),
        )
        ordered_prompts = [requests[i].prompt for i in order]
        slots: List[Optional[Dict[str, Any]]] = [None] * len(requests)
        pending: List[Dict[str, Any]] = []
        with tqdm(total=len(requests), desc=desc, unit="req") as pbar:
            for pos, resp in engine.generate_completed(
                ordered_prompts,
                sampling=sampling,
                max_tokens=gen_cfg.max_tokens,
                max_in_flight=max(gen_cfg.batch_size * 2, 1),
                ensure_token_closure=gen_cfg.ensure_token_closure,
                thinking_budget=gen_cfg.thinking_budget,
            ):
                orig_idx = order[pos]
                row = _build_record(
                    requests[orig_idx],
                    resp,
                    strip_thinking=strip_thinking,
                    extra_fields=extra_fields,
                )
                slots[orig_idx] = row
                pending.append(row)
                pbar.update(1)
                if len(pending) >= gen_cfg.batch_size:
                    if on_batch is not None:
                        on_batch(pending)
                    pending = []
        if pending and on_batch is not None:
            on_batch(pending)
        if any(row is None for row in slots):
            raise RuntimeError("Generation returned an incomplete batch")
        records = [row for row in slots if row is not None]
        if on_generate is not None:
            on_generate(records)
        return records

    records = []
    for start in tqdm(range(0, len(requests), gen_cfg.batch_size), desc=desc):
        batch = requests[start : start + gen_cfg.batch_size]
        responses = engine.generate(
            [r.prompt for r in batch],
            sampling=sampling,
            max_tokens=gen_cfg.max_tokens,
            ensure_token_closure=gen_cfg.ensure_token_closure,
            thinking_budget=gen_cfg.thinking_budget,
        )
        if len(responses) != len(batch):
            raise RuntimeError("Generation returned an incomplete batch")
        batch_records = [
            _build_record(
                req, resp, strip_thinking=strip_thinking, extra_fields=extra_fields
            )
            for req, resp in zip(batch, responses)
        ]
        records.extend(batch_records)
        if on_batch is not None:
            on_batch(batch_records)
    if on_generate is not None:
        on_generate(records)
    return records
