"""Generate grouped responses through the shared inference backend."""

import threading
from typing import Callable, Dict, List, Optional, Tuple

import torch

from astrai.inference.caps import (
    discover_tag_pairs,
    lookup_added_token_id,
    resolve_closure_caps,
)
from astrai.inference.types import GenerationResult
from astrai.trainer.backend import RolloutBackend
from astrai.trainer.rollout.types import _PAD, RawRollout, SamplingParams, T


class RolloutGenerator:
    """Pure generation + decoding for a group of responses per prompt."""

    def __init__(
        self,
        backend: RolloutBackend,
        tokenizer,
        params: SamplingParams,
        output_device=None,
    ):
        self.backend = backend
        self.tokenizer = tokenizer
        self.params = params
        self._tag_pairs = discover_tag_pairs(tokenizer)
        self._im_start_id = lookup_added_token_id(tokenizer, "<|im_start|>")
        self._output_device = (
            output_device
            if output_device is not None
            else getattr(backend, "device", None)
        )
        self._weight_lock = threading.RLock()

    @property
    def policy_version(self) -> int:
        return self.backend.policy_version

    def update_weights(self, policy_version: int) -> int:
        with self._weight_lock:
            return self.backend.update_weights(policy_version)

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T:
        with self._weight_lock:
            return self.backend.apply_weight_update(policy_version, update)

    def with_policy_snapshot(self, inspect: Callable[[int], T]) -> T:
        if not callable(inspect):
            raise TypeError("inspect must be callable")
        with self._weight_lock:
            return self.backend.with_policy_snapshot(inspect)

    @torch.no_grad()
    def generate(
        self,
        batch: Dict,
        params: Optional[SamplingParams] = None,
        *,
        seeds: Optional[List[int]] = None,
    ) -> RawRollout:
        effective = self.params if params is None else params
        with self._weight_lock:
            return self.backend.with_policy_snapshot(
                lambda version: self._generate_eval(batch, version, effective, seeds)
            )

    def _generate_eval(
        self,
        batch: Dict,
        generation_version: int,
        params: SamplingParams,
        seeds: Optional[List[int]] = None,
    ) -> RawRollout:
        prompt_texts, flat_prompt_ids = self._prepare_prompts(batch)
        B, G = len(prompt_texts), params.group_size
        expanded_ids = [list(ids) for ids in flat_prompt_ids for _ in range(G)]

        extra_kw: Dict = {}
        if seeds is not None:
            extra_kw["seeds"] = seeds
        if params.ensure_token_closure or params.thinking_budget is not None:
            extra_kw["caps_list"] = [
                resolve_closure_caps(
                    self._tag_pairs,
                    ids,
                    im_start_id=self._im_start_id,
                    ensure_token_closure=params.ensure_token_closure,
                    thinking_budget=params.thinking_budget,
                )
                for ids in flat_prompt_ids
                for _ in range(G)
            ]

        results = self.backend.generate(
            expanded_ids,
            max_tokens=params.max_tokens,
            sampling=params.to_inference_params(),
            return_logprobs=True,
            return_details=True,
            **extra_kw,
        )
        if len(results) != B * G:
            raise RuntimeError(
                f"Rollout scheduler returned {len(results)} results, expected {B * G}"
            )
        if any(not isinstance(r, GenerationResult) for r in results):
            raise RuntimeError("Rollout scheduler returned an invalid result type")
        failures = [
            f"request {idx}: {r.error_reason or r.finish_reason}"
            for idx, r in enumerate(results)
            if r.error_reason is not None
            or r.finish_reason in ("cancelled", "rejected")
        ]
        if failures:
            raise RuntimeError(f"Rollout generation failed: {', '.join(failures)}")
        if any(len(r.token_ids) != len(r.logprobs) for r in results):
            raise RuntimeError(
                "Rollout scheduler returned misaligned token IDs and logprobs"
            )

        max_len = max((len(r.token_ids) for r in results), default=0)
        max_len = max(max_len, 1)
        device = self._output_device
        P_len = max(len(ids) for ids in flat_prompt_ids)

        prompts_tensor = torch.zeros(B, P_len, dtype=torch.long, device=device)
        prompt_mask = torch.zeros(B, P_len, dtype=torch.bool, device=device)
        for i, ids in enumerate(flat_prompt_ids):
            prompts_tensor[i, -len(ids) :] = torch.tensor(
                ids, dtype=torch.long, device=device
            )
            prompt_mask[i, -len(ids) :] = True

        responses = torch.full((B, G, max_len), _PAD, dtype=torch.long, device=device)
        response_mask = torch.zeros((B, G, max_len), dtype=torch.bool, device=device)
        logprobs_old = torch.zeros((B, G, max_len), dtype=torch.float, device=device)

        response_texts: List[List[str]] = [[] for _ in range(B)]
        finish_reasons: List[List[str]] = [[] for _ in range(B)]
        for flat_idx, result in enumerate(results):
            i, g = divmod(flat_idx, G)
            n = len(result.token_ids)
            if n:
                responses[i, g, :n] = torch.tensor(
                    result.token_ids, dtype=torch.long, device=device
                )
                response_mask[i, g, :n] = True
                logprobs_old[i, g, :n] = torch.tensor(
                    result.logprobs, dtype=torch.float, device=device
                )
            response_texts[i].append(
                self.tokenizer.decode(result.token_ids, skip_special_tokens=True)
            )
            finish_reasons[i].append(result.finish_reason)

        base_msgs = batch.get("messages")
        trajectories = [
            [
                (
                    list(base_msgs[i])
                    if isinstance(base_msgs, list) and i < len(base_msgs)
                    else [{"role": "user", "content": prompt_texts[i]}]
                )
                + [{"role": "assistant", "content": resp}]
                for resp in group
            ]
            for i, group in enumerate(response_texts)
        ]
        gts = batch.get("ground_truth") or batch.get("ground_truths") or []
        extra_info = batch.get("extra_info") or []

        return RawRollout(
            prompts=prompts_tensor,
            prompt_mask=prompt_mask,
            responses=responses,
            response_mask=response_mask,
            logprobs_old=logprobs_old,
            policy_version=generation_version,
            prompt_texts=prompt_texts,
            response_texts=response_texts,
            finish_reasons=finish_reasons,
            messages=trajectories,
            ground_truths=list(gts) if isinstance(gts, (list, tuple)) else [],
            extra_info=list(extra_info)
            if isinstance(extra_info, (list, tuple))
            else [],
        )

    def _prepare_prompts(self, batch: Dict) -> Tuple[List[str], List[List[int]]]:
        if "messages" in batch:
            messages_list = batch["messages"]
        elif "instruction" in batch:
            instructions = batch["instruction"]
            B = len(instructions)
            inputs = batch.get("input") or [""] * B
            outputs = batch.get("output") or [""] * B
            messages_list = [
                self._instruction_to_messages(i, u, o)
                for i, u, o in zip(instructions, inputs, outputs)
            ]
        else:
            raise ValueError(
                "Rollout batch must contain either 'messages' or "
                f"'instruction' (optionally 'input'/'output'); got keys: {list(batch)}"
            )

        try:
            texts = self.tokenizer.apply_chat_template(
                messages_list, tokenize=False, add_generation_prompt=True
            )
            if not (
                isinstance(texts, list)
                and len(texts) == len(messages_list)
                and all(isinstance(t, str) for t in texts)
            ):
                raise TypeError
            ids = self.tokenizer.encode(texts)
            if len(ids) == len(messages_list) and all(isinstance(x, list) for x in ids):
                return texts, ids
        except (TypeError, IndexError, KeyError):
            pass

        texts = [
            self.tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True
            )
            for m in messages_list
        ]
        ids = [
            list(
                self.tokenizer.apply_chat_template(
                    m, tokenize=True, add_generation_prompt=True
                )
            )
            for m in messages_list
        ]
        return texts, ids

    @staticmethod
    def _instruction_to_messages(
        instruction: str, inp: str = "", output: str = ""
    ) -> List[Dict[str, str]]:
        return [
            {"role": role, "content": content}
            for role, content in (
                ("system", instruction),
                ("user", inp),
                ("assistant", output),
            )
            if content
        ]
