"""Sampling with cached host metadata and optional token log probabilities."""

from dataclasses import dataclass
from typing import List, Optional, Union

import torch
from torch import Tensor

from astrai.inference.caps import BlockCap
from astrai.inference.interface import ExecutionRequest


@dataclass(frozen=True)
class SamplingMeta:
    """Batch facts resolved on the host to avoid decode-time GPU synchronization."""

    greedy: bool
    any_temp_not_one: bool
    max_top_k: int
    any_topp_lt1: bool
    has_freq: bool
    has_greedy: bool
    has_caps: bool = False
    has_custom_caps: bool = False


_MASK64 = (1 << 64) - 1


def _seed_uniforms(seeds: List[Optional[int]]) -> Tensor:
    """Map each seed to a uniform in [0, 1) with splitmix64; None rows use the global RNG."""
    values = []
    for seed in seeds:
        if seed is None:
            values.append(float("nan"))
            continue
        z = (seed + 0x9E3779B97F4A7C15) & _MASK64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        values.append(((z ^ (z >> 31)) >> 11) * 2.0**-53)
    uniforms = torch.tensor(values, dtype=torch.float64)
    missing = torch.isnan(uniforms)
    if missing.any():
        uniforms[missing] = torch.rand(int(missing.sum()), dtype=torch.float64)
    return uniforms


def sample(
    logits: Tensor,
    temperature: Union[float, Tensor] = 1.0,
    top_k: Union[int, Tensor] = 0,
    top_p: Union[float, Tensor] = 1.0,
    frequency_penalty: Union[float, Tensor] = 0.0,
    frequency_counts: Optional[Tensor] = None,
    filter_value: float = -float("inf"),
    return_logprobs: bool = False,
    meta: Optional[SamplingMeta] = None,
    seeds: Optional[List[Optional[int]]] = None,
):
    if not torch.is_inference_mode_enabled():
        with torch.inference_mode():
            return _sample_impl(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                frequency_counts=frequency_counts,
                filter_value=filter_value,
                return_logprobs=return_logprobs,
                meta=meta,
                seeds=seeds,
            )
    return _sample_impl(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        frequency_penalty=frequency_penalty,
        frequency_counts=frequency_counts,
        filter_value=filter_value,
        return_logprobs=return_logprobs,
        meta=meta,
        seeds=seeds,
    )


def _sample_impl(
    logits: Tensor,
    temperature: Union[float, Tensor] = 1.0,
    top_k: Union[int, Tensor] = 0,
    top_p: Union[float, Tensor] = 1.0,
    frequency_penalty: Union[float, Tensor] = 0.0,
    frequency_counts: Optional[Tensor] = None,
    filter_value: float = -float("inf"),
    return_logprobs: bool = False,
    meta: Optional[SamplingMeta] = None,
    seeds: Optional[List[Optional[int]]] = None,
):
    """Apply frequency penalty, temperature, top-k and top-p, then sample.

    Positive-temperature rows report scores after penalties and temperature,
    before top-k/top-p. Greedy rows report raw model log probabilities.
    The caller supplies frequency counts. Per-request seeds leave the global
    RNG unchanged.
    The worker supplies cached metadata; standalone callers may use scalars
    or per-row tensors without it.
    """
    if not isinstance(return_logprobs, bool):
        raise TypeError("return_logprobs must be a bool")
    if meta is None:
        meta = SamplingMeta(
            greedy=bool((temperature == 0).all())
            if isinstance(temperature, Tensor)
            else temperature == 0,
            has_greedy=bool((temperature == 0).any())
            if isinstance(temperature, Tensor)
            else temperature == 0,
            any_temp_not_one=bool((temperature != 1).any())
            if isinstance(temperature, Tensor)
            else temperature != 1,
            max_top_k=max(0, int(top_k.max()))
            if isinstance(top_k, Tensor)
            else max(0, top_k),
            any_topp_lt1=bool((top_p < 1).any())
            if isinstance(top_p, Tensor)
            else top_p < 1,
            has_freq=bool((frequency_penalty != 0).any())
            if isinstance(frequency_penalty, Tensor)
            else frequency_penalty != 0,
        )
    raw_logits = logits
    if not meta.greedy or meta.has_freq:
        logits = logits.float()
    if meta.has_freq and frequency_counts is not None:
        penalty = (
            frequency_penalty.to(device=logits.device, dtype=torch.float32).view(-1, 1)
            if isinstance(frequency_penalty, Tensor)
            else float(frequency_penalty)
        )
        logits = logits - frequency_counts * penalty

    greedy_rows = None
    if not meta.greedy and meta.any_temp_not_one:
        if isinstance(temperature, Tensor):
            temp = temperature.to(device=logits.device).view(-1, 1)
            if meta.has_greedy:
                greedy_rows = temp == 0
                greedy_tokens = logits.argmax(dim=-1)
                temp = temp.masked_fill(greedy_rows, 1.0)
            logits = logits / temp.clamp(min=1e-8)
        else:
            logits = logits / max(temperature, 1e-8)

    if return_logprobs:
        scores = raw_logits if meta.greedy else logits
        if greedy_rows is not None:
            scores = torch.where(greedy_rows, raw_logits, scores)
        log_probs = scores.float().log_softmax(-1)

    if meta.greedy:
        tokens = logits.argmax(dim=-1)
    else:
        k = min(meta.max_top_k, logits.size(-1))
        if k > 0:
            values = torch.topk(logits, k, dim=-1).values
            if isinstance(top_k, Tensor):
                ks = top_k.to(logits.device, non_blocking=True).clamp(min=0, max=k)
                thresholds = values.gather(
                    -1, (ks - 1).clamp(min=0).long().unsqueeze(-1)
                )
                thresholds = torch.where(
                    ks.unsqueeze(-1) > 0, thresholds, -float("inf")
                )
            else:
                thresholds = values[..., -1:]
            logits[logits < thresholds] = filter_value
        if meta.any_topp_lt1:
            ps = (
                top_p.to(logits.device, non_blocking=True).view(-1, 1)
                if isinstance(top_p, Tensor)
                else top_p
            )
            sorted_logits, indices = torch.sort(logits, descending=True, dim=-1)
            remove = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > ps
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(
                1, indices, remove
            )
            logits[mask] = filter_value
        probabilities = torch.softmax(logits, dim=-1)
        if seeds is None:
            tokens = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
        else:
            if len(seeds) != logits.shape[0]:
                raise ValueError("sampling seeds must match the batch size")
            # One stateless uniform per row and a batched inverse-CDF draw, instead
            # of a Generator plus multinomial launch per row on every decode step.
            uniforms = _seed_uniforms(seeds).to(logits.device, non_blocking=True)
            cdf = probabilities.double().cumsum(dim=-1)
            target = (uniforms * cdf[:, -1]).unsqueeze(-1)
            tokens = torch.searchsorted(cdf, target, right=True).squeeze(-1)
            tokens = tokens.clamp_(max=probabilities.size(-1) - 1)
        if greedy_rows is not None:
            tokens = torch.where(greedy_rows.squeeze(-1), greedy_tokens, tokens)
    if return_logprobs:
        return tokens, log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return tokens


@dataclass
class BlockCapBatchState:
    """Vectorized device-side state for all :class:`BlockCap` instances in a batch.

    Built once when the ordered batch signature changes, then updated in O(1)
    directly on-device from ``cached.last_tokens`` with zero CPU-GPU sync so
    overlap scheduling stays enabled under ``ensure_token_closure=True``.
    """

    row_idx: Tensor
    open_id: Tensor
    close_id: Tensor
    max_tokens: Tensor
    max_blocks: Tensor
    close_flat: Tensor
    open_valid_cap: Tensor
    open_flat: Tensor
    eos_cap_idx: Tensor
    eos_flat: Tensor
    in_block: Tensor
    tokens_in_block: Tensor
    completed_blocks: Tensor

    @classmethod
    def from_requests(
        cls,
        requests: List[ExecutionRequest],
        device,
        vocab_size: int,
    ) -> Optional["BlockCapBatchState"]:
        rows: List[int] = []
        open_ids: List[int] = []
        close_ids: List[int] = []
        max_toks: List[int] = []
        max_blks: List[int] = []
        in_blks: List[bool] = []
        toks_in: List[int] = []
        done_blks: List[int] = []
        open_valid_cap: List[int] = []
        open_flat: List[int] = []
        eos_cap: List[int] = []
        eos_flat: List[int] = []

        for row, req in enumerate(requests):
            for cap in req.sampling.caps:
                if not isinstance(cap, BlockCap):
                    continue
                cid = cap.close_id
                if not (0 <= cid < vocab_size):
                    continue
                cap_idx = len(rows)
                oid = (
                    cap.open_id
                    if cap.open_id is not None and 0 <= cap.open_id < vocab_size
                    else -1
                )
                in_b, t_in, c_b = cap._state(req.output_ids)
                rows.append(row)
                open_ids.append(oid)
                close_ids.append(cid)
                max_toks.append(-1 if cap.max_tokens is None else cap.max_tokens)
                max_blks.append(-1 if cap.max_blocks is None else cap.max_blocks)
                in_blks.append(in_b)
                toks_in.append(t_in)
                done_blks.append(c_b)
                if oid >= 0 and oid != cid:
                    open_valid_cap.append(cap_idx)
                    open_flat.append(row * vocab_size + oid)
                for eid in cap.eos_token_ids:
                    if 0 <= eid < vocab_size and eid != cid:
                        eos_cap.append(cap_idx)
                        eos_flat.append(row * vocab_size + eid)

        if not rows:
            return None

        pin = str(device).startswith("cuda")

        def _t(values, dtype):
            return torch.tensor(values, dtype=dtype, pin_memory=pin).to(
                device, non_blocking=True
            )

        row_t = _t(rows, torch.long)
        close_t = _t(close_ids, torch.long)
        return cls(
            row_idx=row_t,
            open_id=_t(open_ids, torch.long),
            close_id=close_t,
            max_tokens=_t(max_toks, torch.long),
            max_blocks=_t(max_blks, torch.long),
            close_flat=row_t * vocab_size + close_t,
            open_valid_cap=_t(open_valid_cap, torch.long),
            open_flat=_t(open_flat, torch.long),
            eos_cap_idx=_t(eos_cap, torch.long),
            eos_flat=_t(eos_flat, torch.long),
            in_block=_t(in_blks, torch.bool),
            tokens_in_block=_t(toks_in, torch.long),
            completed_blocks=_t(done_blks, torch.long),
        )

    def advance(self, last_tokens: Tensor) -> None:
        """Advance all block states by one device-resident sampled token per row."""
        tok = last_tokens[self.row_idx].to(torch.long)
        closing = self.in_block & (tok == self.close_id)
        opening = (~self.in_block) & (self.open_id >= 0) & (tok == self.open_id)
        staying_open = self.in_block & (~closing)

        self.in_block = (self.in_block & (~closing)) | opening
        self.tokens_in_block = torch.where(
            staying_open,
            self.tokens_in_block + 1,
            torch.zeros_like(self.tokens_in_block),
        )
        self.completed_blocks = self.completed_blocks + closing.long()

    def apply(self, logits: Tensor, filter_value: float = -float("inf")) -> Tensor:
        """Apply all block closure and budget masks in-place on a cloned copy."""
        out = logits.clone().contiguous()
        flat = out.view(-1)
        fv = torch.tensor(filter_value, dtype=out.dtype, device=out.device)

        closed = ~self.in_block
        force_close = (
            self.in_block
            & (self.max_tokens >= 0)
            & (self.tokens_in_block >= self.max_tokens)
        )
        open_normal = self.in_block & (~force_close)

        close_vals = torch.where(closed, fv, flat[self.close_flat])
        flat.scatter_reduce_(
            0, self.close_flat, close_vals, reduce="amin", include_self=True
        )

        if self.open_flat.numel() > 0:
            cap_i = self.open_valid_cap
            block_open = open_normal[cap_i] | (
                closed[cap_i]
                & (self.max_blocks[cap_i] >= 0)
                & (self.completed_blocks[cap_i] >= self.max_blocks[cap_i])
            )
            open_vals = torch.where(block_open, fv, flat[self.open_flat])
            flat.scatter_reduce_(
                0, self.open_flat, open_vals, reduce="amin", include_self=True
            )

        if self.eos_flat.numel() > 0:
            eos_vals = torch.where(
                open_normal[self.eos_cap_idx], fv, flat[self.eos_flat]
            )
            flat.scatter_reduce_(
                0, self.eos_flat, eos_vals, reduce="amin", include_self=True
            )

        row_force = torch.zeros(out.size(0), dtype=torch.int32, device=out.device)
        row_force.index_add_(0, self.row_idx, force_close.to(torch.int32))
        saved_close = flat[self.close_flat].clone()
        out = torch.where((row_force > 0).unsqueeze(-1), fv, out)
        flat = out.view(-1)
        restored = torch.where(force_close, saved_close, flat[self.close_flat])
        flat.scatter_reduce_(
            0, self.close_flat, restored, reduce="amax", include_self=True
        )
        return out


def apply_logit_caps(
    logits: Tensor,
    requests,
    filter_value: float = -float("inf"),
    cap_state: Optional[BlockCapBatchState] = None,
) -> Tensor:
    """Apply per-request ``sampling.caps`` and return a masked copy.

    Uses vectorized :class:`BlockCapBatchState` when all active caps are
    :class:`BlockCap`; falls back to sequential ``cap.apply`` only when a
    request attaches a custom :class:`LogitCap`.
    """
    if cap_state is not None:
        return cap_state.apply(logits, filter_value=filter_value)
    has_custom = any(
        not isinstance(cap, BlockCap) for req in requests for cap in req.sampling.caps
    )
    if not has_custom:
        state = BlockCapBatchState.from_requests(
            requests, logits.device, logits.size(-1)
        )
        return (
            state.apply(logits, filter_value=filter_value)
            if state is not None
            else logits.clone()
        )
    out = logits.clone()
    for row, req in enumerate(requests):
        caps = req.sampling.caps
        if not caps:
            continue
        row_logits = out[row]
        output_ids = req.output_ids
        for cap in caps:
            cap.apply(row_logits, output_ids, filter_value=filter_value)
    return out
