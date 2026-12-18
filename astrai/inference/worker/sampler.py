"""Sampling with cached host metadata and optional token log probabilities."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from astrai.inference.caps import BlockCap
from astrai.inference.interface import ExecutionRequest, RequestIdentity

BlockCapHostCache = OrderedDict[
    RequestIdentity, Tuple[int, Tuple[Tuple[bool, int, int], ...]]
]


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
    """Vectorized device-side state for :class:`BlockCap` instances in a batch."""

    batch_size: int
    row_idx: Tensor
    open_id: Tensor
    close_id: Tensor
    max_tokens: Tensor
    max_blocks: Tensor
    in_block: Tensor
    tokens_in_block: Tensor
    completed_blocks: Tensor
    close_flat: Tensor
    all_flat: Tensor
    open_cap: Tensor
    eos_cap: Tensor
    has_open: bool
    has_max_tokens: bool
    has_max_blocks: bool
    _min_budget_remaining: Optional[int]
    _row_force: Optional[Tensor] = None
    _fv_cache: Dict[Tuple[float, torch.dtype], Tensor] = field(default_factory=dict)

    @classmethod
    def from_requests(
        cls,
        requests: Sequence[ExecutionRequest],
        device,
        vocab_size: int,
        *,
        host_cache: Optional[BlockCapHostCache] = None,
        max_cache_entries: int = 256,
    ) -> Optional["BlockCapBatchState"]:
        entries: List[Tuple[int, int, int, int, int, int, int, int]] = []
        open_pairs: List[Tuple[int, int]] = []
        eos_pairs: List[Tuple[int, int]] = []
        has_max_tokens = False
        has_max_blocks = False
        min_budget: Optional[int] = None

        for row, req in enumerate(requests):
            caps = req.sampling.caps
            if not caps:
                continue
            valid_caps = [
                cap
                for cap in caps
                if isinstance(cap, BlockCap) and 0 <= cap.close_id < vocab_size
            ]
            if not valid_caps:
                continue

            out_ids = req.output_ids
            out_len = len(out_ids)
            cached = host_cache.get(req.identity) if host_cache is not None else None
            if (
                cached is not None
                and cached[0] <= out_len
                and len(cached[1]) == len(valid_caps)
            ):
                scanned_len, prev_states = cached
                if scanned_len < out_len:
                    delta = out_ids[scanned_len:]
                    states = tuple(
                        cap.advance_state(prev, delta)
                        for cap, prev in zip(valid_caps, prev_states)
                    )
                else:
                    states = prev_states
            else:
                states = tuple(cap._state(out_ids) for cap in valid_caps)

            if host_cache is not None and max_cache_entries > 0:
                host_cache[req.identity] = (out_len, states)
                host_cache.move_to_end(req.identity)
                while len(host_cache) > max_cache_entries:
                    host_cache.popitem(last=False)

            row_base = row * vocab_size
            for cap, (in_b, t_in, c_b) in zip(valid_caps, states):
                cid = cap.close_id
                oid = (
                    cap.open_id
                    if cap.open_id is not None and 0 <= cap.open_id < vocab_size
                    else -1
                )
                mtok = -1 if cap.max_tokens is None else cap.max_tokens
                mblk = -1 if cap.max_blocks is None else cap.max_blocks
                if mtok >= 0:
                    has_max_tokens = True
                    if in_b:
                        rem = max(0, mtok - t_in)
                        min_budget = rem if min_budget is None else min(min_budget, rem)
                    elif oid >= 0 and (mblk < 0 or c_b < mblk):
                        rem = mtok + 1
                        min_budget = rem if min_budget is None else min(min_budget, rem)
                if mblk >= 0:
                    has_max_blocks = True

                cap_idx = len(entries)
                entries.append((row, oid, cid, mtok, mblk, int(in_b), t_in, c_b))
                if oid >= 0 and oid != cid:
                    open_pairs.append((cap_idx, row_base + oid))
                for eid in cap.eos_token_ids:
                    if 0 <= eid < vocab_size and eid != cid:
                        eos_pairs.append((cap_idx, row_base + eid))

        if not entries:
            return None

        target_device = torch.device(device)
        pin = target_device.type == "cuda"

        # Pack all 8 per-cap columns into one H2D transfer instead of 8.
        cols = list(zip(*entries))
        packed = torch.tensor(cols, dtype=torch.long, pin_memory=pin).to(
            target_device, non_blocking=True
        )
        (
            row_idx,
            open_id,
            close_id,
            max_tokens,
            max_blocks,
            in_block_i,
            tokens_in_block,
            completed_blocks,
        ) = packed.unbind(0)
        in_block = in_block_i.to(torch.bool)
        tokens_in_block = tokens_in_block.clone()
        completed_blocks = completed_blocks.clone()

        close_flat = row_idx * vocab_size + close_id
        flat_parts = [close_flat]

        # Pack open_pairs and eos_pairs into a single optional H2D transfer.
        n_open = len(open_pairs)
        n_eos = len(eos_pairs)
        if n_open or n_eos:
            aux_caps = [c for c, _ in open_pairs] + [c for c, _ in eos_pairs]
            aux_flats = [f for _, f in open_pairs] + [f for _, f in eos_pairs]
            aux = torch.tensor(
                [aux_caps, aux_flats], dtype=torch.long, pin_memory=pin
            ).to(target_device, non_blocking=True)
            open_cap = aux[0, :n_open]
            eos_cap = aux[0, n_open:]
            if n_open:
                flat_parts.append(aux[1, :n_open])
            if n_eos:
                flat_parts.append(aux[1, n_open:])
        else:
            empty = torch.empty(0, dtype=torch.long, device=target_device)
            open_cap = empty
            eos_cap = empty

        all_flat = flat_parts[0] if len(flat_parts) == 1 else torch.cat(flat_parts)
        row_force = (
            torch.empty(len(requests), dtype=torch.int32, device=target_device)
            if min_budget is not None
            else None
        )
        return cls(
            batch_size=len(requests),
            row_idx=row_idx,
            open_id=open_id,
            close_id=close_id,
            max_tokens=max_tokens,
            max_blocks=max_blocks,
            in_block=in_block,
            tokens_in_block=tokens_in_block,
            completed_blocks=completed_blocks,
            close_flat=close_flat,
            all_flat=all_flat,
            open_cap=open_cap,
            eos_cap=eos_cap,
            has_open=n_open > 0,
            has_max_tokens=has_max_tokens,
            has_max_blocks=has_max_blocks,
            _min_budget_remaining=min_budget,
            _row_force=row_force,
        )

    def advance(self, last_tokens: Tensor) -> None:
        """Advance all block states in-place by one device-resident sampled token."""
        tok = last_tokens[self.row_idx].to(torch.long)
        closing = self.in_block & (tok == self.close_id)
        if self.has_open:
            opening = (~self.in_block) & (self.open_id >= 0) & (tok == self.open_id)
            self.in_block.logical_and_(~closing).logical_or_(opening)
            staying_open = self.in_block & ~opening
        else:
            self.in_block.logical_and_(~closing)
            staying_open = self.in_block
        if self._min_budget_remaining is not None:
            self.tokens_in_block.add_(1).masked_fill_(~staying_open, 0)
            if self._min_budget_remaining > 0:
                self._min_budget_remaining -= 1
        if self.has_max_blocks:
            self.completed_blocks.add_(closing.to(torch.long))

    def _filter_scalar(self, filter_value: float, dtype: torch.dtype, device) -> Tensor:
        key = (filter_value, dtype)
        cached = self._fv_cache.get(key)
        if cached is None or cached.device != device:
            cached = torch.tensor(filter_value, dtype=dtype, device=device)
            self._fv_cache[key] = cached
        return cached

    def apply(
        self,
        logits: Tensor,
        filter_value: float = -float("inf"),
        *,
        in_place: bool = False,
    ) -> Tensor:
        """Apply all block closure and budget masks (clones unless ``in_place=True``)."""
        if in_place and logits.is_contiguous():
            out = logits
        else:
            out = logits.clone().contiguous()
        flat = out.view(-1)
        fv = self._filter_scalar(filter_value, out.dtype, out.device)

        closed = ~self.in_block
        check_budget = (
            self._min_budget_remaining is not None and self._min_budget_remaining <= 0
        )
        if check_budget:
            force = (
                self.in_block
                & (self.max_tokens >= 0)
                & (self.tokens_in_block >= self.max_tokens)
            )
            open_norm = self.in_block & ~force
        else:
            force = None
            open_norm = self.in_block

        mask_parts = [closed]
        if self.has_open:
            if self.has_max_blocks:
                block_open = open_norm | (
                    closed
                    & (self.max_blocks >= 0)
                    & (self.completed_blocks >= self.max_blocks)
                )
            else:
                block_open = open_norm
            mask_parts.append(block_open[self.open_cap])
        if self.eos_cap.numel() > 0:
            mask_parts.append(open_norm[self.eos_cap])

        all_mask = mask_parts[0] if len(mask_parts) == 1 else torch.cat(mask_parts)
        flat.scatter_reduce_(
            0,
            self.all_flat,
            torch.where(all_mask, fv, flat[self.all_flat]),
            reduce="amin",
        )

        if force is not None:
            row_force = self._row_force
            if row_force is None or row_force.size(0) != out.size(0):
                row_force = torch.empty(
                    out.size(0), dtype=torch.int32, device=out.device
                )
                self._row_force = row_force
            row_force.zero_().index_add_(0, self.row_idx, force.to(torch.int32))
            saved_close = flat[self.close_flat].clone()
            out.masked_fill_((row_force > 0).unsqueeze(-1), filter_value)
            flat.scatter_reduce_(
                0,
                self.close_flat,
                torch.where(force, saved_close, flat[self.close_flat]),
                reduce="amax",
            )
        return out


def apply_logit_caps(
    logits: Tensor,
    requests: Sequence[ExecutionRequest],
    filter_value: float = -float("inf"),
    cap_state: Optional[BlockCapBatchState] = None,
    *,
    host_cache: Optional[BlockCapHostCache] = None,
    max_cache_entries: int = 256,
    in_place: bool = False,
) -> Tensor:
    """Apply per-request ``sampling.caps`` (vectorized for ``BlockCap``).

    Vectorized :class:`BlockCapBatchState` runs for every ``BlockCap`` even
    when other rows attach custom :class:`LogitCap` implementations; custom
    caps then run sequentially only on the rows that declare them.
    """
    state = cap_state
    if state is None:
        state = BlockCapBatchState.from_requests(
            requests,
            logits.device,
            logits.size(-1),
            host_cache=host_cache,
            max_cache_entries=max_cache_entries,
        )

    if state is not None:
        out = state.apply(logits, filter_value=filter_value, in_place=in_place)
    elif in_place and logits.is_contiguous():
        out = logits
    else:
        out = logits.clone()

    for row, req in enumerate(requests):
        caps = req.sampling.caps
        if not caps:
            continue
        custom = [cap for cap in caps if not isinstance(cap, BlockCap)]
        if not custom:
            continue
        row_logits = out[row]
        output_ids = req.output_ids
        for cap in custom:
            cap.apply(row_logits, output_ids, filter_value=filter_value)
    return out
