"""Stage 3 (score): metrics, ``<think>`` splitting, loglikelihood, and code sandbox."""

import contextlib
import math
import multiprocessing
import os
import signal
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from ctypes import c_byte
from math import ceil
from numbers import Integral
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
import tqdm

from astrai.evaluation.report import EvaluationResult, summarize_code

if TYPE_CHECKING:
    from astrai.inference import InferenceEngine

if sys.platform == "linux":
    import resource


def split_thinking(
    text: str,
    open_tag: str = "<think>",
    close_tag: str = "</think>",
    *,
    prefilled_think: bool = False,
) -> Tuple[str, str, bool]:
    """Split a model response into ``(think, answer, closed)``."""
    if close_tag in text:
        before, answer = text.rsplit(close_tag, 1)
        think = before.split(open_tag, 1)[1] if open_tag in before else before
        return think.strip(), answer.strip(), True
    if open_tag in text:
        return text.split(open_tag, 1)[1].strip(), "", False
    if prefilled_think:
        return text.strip(), "", False
    return "", text, True


def summarize_generation_stats(
    responses: Sequence[str],
    *,
    tokenizer: Any = None,
    prefilled_think: bool = False,
) -> Dict[str, Any]:
    """Compute truncation and length diagnostics over raw generated strings."""
    n = len(responses)
    if not n:
        return {
            "count": 0,
            "unclosed_think_count": 0,
            "unclosed_think_ratio": 0.0,
            "avg_response_chars": 0.0,
            "p95_response_chars": 0.0,
            "avg_think_chars": 0.0,
            "avg_answer_chars": 0.0,
        }
    splits = [split_thinking(r, prefilled_think=prefilled_think) for r in responses]
    unclosed = sum(not closed for _, _, closed in splits)
    resp_lens = [len(r) for r in responses]
    stats: Dict[str, Any] = {
        "count": n,
        "unclosed_think_count": unclosed,
        "unclosed_think_ratio": unclosed / n,
        "avg_response_chars": round(float(np.mean(resp_lens)), 2),
        "p95_response_chars": round(float(np.percentile(resp_lens, 95)), 2),
        "avg_think_chars": round(float(np.mean([len(t) for t, _, _ in splits])), 2),
        "avg_answer_chars": round(float(np.mean([len(a) for _, a, _ in splits])), 2),
    }
    if tokenizer is not None:
        tok_lens = [len(tokenizer.encode(r)) for r in responses]
        stats["avg_response_tokens"] = round(float(np.mean(tok_lens)), 2)
        stats["p95_response_tokens"] = round(float(np.percentile(tok_lens, 95)), 2)
    return stats


def group_by_index(records: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group generated sample records by ``index``, ordered by ``sample_index``."""
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[int(row["index"])].append(row)
    return [
        sorted(grouped[idx], key=lambda r: int(r.get("sample_index", 0)))
        for idx in sorted(grouped)
    ]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("Cannot average an empty sequence")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Values must be finite")
    return math.fsum(values) / len(values)


def pass_at_k(n: int, correct: int, k: int) -> float:
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in (n, correct, k)):
        raise ValueError("n, correct and k must be integers")
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("Expected 0 <= correct <= n and 1 <= k <= n")
    if n - correct < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - correct + 1, n + 1))


def score_results(
    results: Sequence[Tuple[str, int, int]],
    k_values: Tuple[int, ...],
) -> Dict:
    """Unbiased pass@k per problem; per-problem k entries are None when n < k."""
    scores: Dict[int, List[float]] = {k: [] for k in k_values}
    output: Dict = {}
    for task_id, n, passed in results:
        entry = {"task_id": task_id, "n": n, "passed": passed}
        for k in k_values:
            if k <= n:
                pk = round(pass_at_k(n, passed, k), 4)
                entry[f"pass@{k}"] = pk
                scores[k].append(pk)
            else:
                entry[f"pass@{k}"] = None
        output[str(task_id)] = entry

    summary = {}
    for k in k_values:
        vals = scores[k]
        summary[f"pass@{k}"] = round(float(np.mean(vals)), 4) if vals else None
    output["_summary"] = summary
    return output


def causal_sequence_logits(
    model: torch.nn.Module,
    rows: List[List[int]],
    device: str,
    position_ids: Optional[List[List[int]]] = None,
    group_ids: Optional[List[List[int]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return logits [B, S, V] and valid-token mask [B, S]."""
    n = len(rows)
    max_len = max(len(r) for r in rows)
    ids = torch.zeros(n, max_len, dtype=torch.long, device=device)
    key_pad = torch.zeros(n, 1, 1, max_len, dtype=torch.bool, device=device)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        key_pad[i, 0, 0, : len(r)] = True

    pos = None
    if position_ids is not None:
        pos = torch.zeros(n, max_len, dtype=torch.long, device=device)
        for i, p in enumerate(position_ids):
            pos[i, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)

    causal = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool, device=device))
    mask = key_pad & causal
    if group_ids is not None:
        doc = torch.full((n, max_len), -1, dtype=torch.long, device=device)
        for i, g in enumerate(group_ids):
            doc[i, : len(g)] = torch.tensor(g, dtype=torch.long, device=device)
        mask = mask & (doc[:, None, :, None] == doc[:, None, None, :])

    with torch.inference_mode():
        logits = model(ids, position_ids=pos, input_mask=mask)["logits"]
    return logits, key_pad.squeeze(1).squeeze(1)


def packed_sequence_logits(
    model: torch.nn.Module,
    rows: Sequence[Sequence[int]],
    device: str,
) -> Tuple[Optional[torch.Tensor], List[Tuple[int, int]]]:
    """Run packed varlen causal forward via ``cu_seqlens`` (zero padding, no 4D mask).

    Returns ``(flat_logits, spans)`` where ``flat_logits`` has shape
    ``[total_tokens, vocab]`` (or ``None`` when all rows are empty) and
    ``spans[i] = (start, end)`` slices row ``i`` inside ``flat_logits``.
    """
    flat_ids: List[int] = []
    flat_pos: List[int] = []
    cu: List[int] = [0]
    spans: List[Tuple[int, int]] = []
    for row in rows:
        start = len(flat_ids)
        n = len(row)
        if n > 0:
            flat_ids.extend(row)
            flat_pos.extend(range(n))
            cu.append(start + n)
        spans.append((start, start + n))

    if not flat_ids:
        return None, spans

    ids = torch.tensor([flat_ids], dtype=torch.long, device=device)
    pos = torch.tensor([flat_pos], dtype=torch.long, device=device)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    with torch.inference_mode():
        logits = model(ids, position_ids=pos, cu_seqlens=cu_seqlens)["logits"]
    return logits.squeeze(0), spans


def loglikelihood_batched(
    model: Union[torch.nn.Module, "InferenceEngine"],
    requests: List[Tuple[List[int], List[int]]],
    device: str,
    max_model_len: int,
) -> List[float]:
    """Summed log-probability of each continuation given its context."""
    if not requests:
        return []

    if max_model_len <= 1:
        return [-math.inf] * len(requests)

    if hasattr(model, "score") and not isinstance(model, torch.nn.Module):
        effective_max = min(
            max_model_len, getattr(model, "_max_seq_len", None) or max_model_len
        )
        scores = [-math.inf] * len(requests)
        scorable_indices: List[int] = []
        prompts: List[List[int]] = []
        conts: List[List[int]] = []
        for idx, (ctx_ids, cont_ids) in enumerate(requests):
            if not cont_ids:
                continue
            full = list(ctx_ids) + list(cont_ids)
            if len(full) > effective_max:
                full = full[len(full) - effective_max :]
            split = max(len(full) - len(cont_ids), 1)
            if split >= len(full):
                continue
            scorable_indices.append(idx)
            prompts.append(full[:split])
            conts.append(full[split:])
        if scorable_indices:
            raw_scores = model.score(prompts, conts)
            for idx, score in zip(scorable_indices, raw_scores):
                if score is not None:
                    scores[idx] = float(score)
        return scores

    rows: List[List[int]] = []
    starts: List[int] = []
    for ctx_ids, cont_ids in requests:
        input_ids = list(ctx_ids) + list(cont_ids)
        if len(input_ids) > max_model_len:
            input_ids = input_ids[len(input_ids) - max_model_len :]
        rows.append(input_ids)
        starts.append(len(input_ids) - len(cont_ids))

    if not any(rows):
        return [-math.inf] * len(requests)

    logits, _ = causal_sequence_logits(model, rows, device)

    scores = [-math.inf] * len(requests)
    for i, (ids, start) in enumerate(zip(rows, starts)):
        end = min(len(ids), logits.size(1) + 1)
        valid_start = max(start, 1)
        if valid_start >= end:
            continue
        pos_logits = logits[i, valid_start - 1 : end - 1].float()
        targets = torch.tensor(
            ids[valid_start:end], dtype=torch.long, device=logits.device
        )
        scores[i] = (
            torch.nn.functional.log_softmax(pos_logits, dim=-1)
            .gather(1, targets.unsqueeze(-1))
            .sum()
            .item()
        )
    return scores


def _execute_worker(code: str, timeout: float, directory: str, passed: c_byte) -> None:
    os.setsid()
    os.chdir(directory)
    with open("/proc/self/statm") as memory:
        baseline = int(memory.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    limits = (
        (resource.RLIMIT_AS, baseline + 512 * 1024**2),
        (resource.RLIMIT_FSIZE, 16 * 1024**2),
        (resource.RLIMIT_CPU, max(1, ceil(timeout))),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 64),
    )
    for kind, limit in limits:
        hard = resource.getrlimit(kind)[1]
        limit = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
        resource.setrlimit(kind, (limit, limit))
    with open(os.devnull, "w") as output:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                exec(code, {})
            except BaseException:
                return
    passed.value = True


def _execute_one(args: Tuple[str, float]) -> bool:
    """Fork a worker with 512 MiB additional address space and 16 MiB/file limits."""
    full_code, timeout = args
    context = multiprocessing.get_context("fork")
    passed = context.Value("b", False, lock=False)
    with tempfile.TemporaryDirectory(prefix="eval-") as directory:
        proc = context.Process(
            target=_execute_worker, args=(full_code, timeout, directory, passed)
        )
        proc.start()
        try:
            proc.join(timeout)
            return proc.exitcode == 0 and bool(passed.value)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if proc.is_alive():
                proc.kill()
            proc.join()
            proc.close()


def run_code_tests(
    items: Sequence[Any],
    codes_for: Callable[[Any], Tuple[str, Sequence[Tuple[str, float]]]],
    test_workers: int,
    desc: str = "Testing",
) -> List[Tuple[str, int, int]]:
    """Execute generated code for each item in a process pool with deduplication."""
    results: List[Tuple[str, int, int]] = []
    with ProcessPoolExecutor(max_workers=test_workers) as pool:
        for item in tqdm.tqdm(items, desc=desc, unit="problem"):
            task_id, codes = codes_for(item)
            unique = list(dict.fromkeys(codes))
            outcomes = dict(zip(unique, pool.map(_execute_one, unique)))
            passed = sum(1 for code in codes if outcomes[code])
            results.append((task_id, len(codes), passed))
    return results


def score_code_records(
    records: Sequence[Dict[str, Any]],
    *,
    task: str,
    codes_for: Callable[
        [List[Dict[str, Any]]], Tuple[str, Sequence[Tuple[str, float]]]
    ],
    k_values: Tuple[int, ...],
    test_workers: int,
    metadata: Dict[str, Any],
) -> Tuple[EvaluationResult, Dict[str, Any]]:
    """Strategy helper shared by code benchmarks: group -> execute -> pass@k -> summarize."""
    grouped = group_by_index(records)
    outcomes = run_code_tests(grouped, codes_for, test_workers)
    scored = score_results(outcomes, k_values)
    return summarize_code(task, scored, metadata), scored
