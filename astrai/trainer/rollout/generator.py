"""Generate grouped responses through the shared inference backend."""

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from astrai.inference.caps import (
    discover_tag_pairs,
    lookup_added_token_id,
    resolve_closure_caps,
)
from astrai.inference.types import GenerationResult, RequestSpec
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

    @property
    def policy_version(self) -> int:
        return self.backend.policy_version

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T:
        return self.backend.apply_weight_update(policy_version, update)

    @torch.no_grad()
    def generate(
        self,
        batch: Dict,
        params: Optional[SamplingParams] = None,
        *,
        seeds: Optional[List[int]] = None,
    ) -> RawRollout:
        effective = self.params if params is None else params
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
        prompt_texts, flat_prompt_ids = self._prepare_prompts(
            batch, enable_thinking=params.enable_thinking
        )
        B, G = len(prompt_texts), params.group_size
        expanded_ids = [list(ids) for ids in flat_prompt_ids for _ in range(G)]
        if seeds is not None and len(seeds) != len(expanded_ids):
            raise ValueError("seeds must contain one entry per generated sample")
        base_sampling = params.to_inference_params()
        use_caps = params.ensure_token_closure or params.thinking_budget is not None
        specs: List[RequestSpec] = []
        for idx, ids in enumerate(expanded_ids):
            req_sampling = base_sampling
            if seeds is not None:
                req_sampling = req_sampling.with_overrides(seed=seeds[idx])
            if use_caps:
                req_sampling = req_sampling.with_overrides(
                    caps=resolve_closure_caps(
                        self._tag_pairs,
                        ids,
                        im_start_id=self._im_start_id,
                        ensure_token_closure=params.ensure_token_closure,
                        thinking_budget=params.thinking_budget,
                    )
                )
            specs.append(
                RequestSpec(
                    prompt_ids=tuple(ids),
                    max_tokens=params.max_tokens,
                    sampling=req_sampling,
                )
            )

        results = self.backend.generate(specs, return_logprobs=True)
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
        raw_extra = batch.get("extra_info") or []
        batch_tools = batch.get("tools")
        prefilled_flags = [p.rstrip().endswith("<think>") for p in prompt_texts]
        has_extra = isinstance(raw_extra, (list, tuple)) and len(raw_extra) > 0
        has_tools = isinstance(batch_tools, (list, tuple)) and any(batch_tools)
        if has_extra or has_tools or any(prefilled_flags):
            extra_info: List[Dict[str, Any]] = []
            for i in range(B):
                base = (
                    raw_extra[i]
                    if has_extra
                    and i < len(raw_extra)
                    and isinstance(raw_extra[i], dict)
                    else {}
                )
                info = dict(base)
                if (
                    has_tools
                    and i < len(batch_tools)
                    and batch_tools[i]
                    and "tools" not in info
                ):
                    info["tools"] = batch_tools[i]
                if prefilled_flags[i] and "prefilled_think" not in info:
                    info["prefilled_think"] = True
                extra_info.append(info)
        else:
            extra_info = []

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
            extra_info=extra_info,
        )

    def _encode_batch(
        self, texts: List[str], expected: int
    ) -> Optional[List[List[int]]]:
        try:
            ids = self.tokenizer.encode(texts, add_special_tokens=False)
        except TypeError:
            try:
                ids = self.tokenizer.encode(texts)
            except (TypeError, AttributeError):
                return None
        except (AttributeError, ValueError):
            return None
        if (
            isinstance(ids, list)
            and len(ids) == expected
            and all(isinstance(row, list) for row in ids)
        ):
            return ids
        return None

    def _prepare_prompts(
        self, batch: Dict, *, enable_thinking: Optional[bool] = None
    ) -> Tuple[List[str], List[List[int]]]:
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

        B = len(messages_list)
        raw_tools = batch.get("tools")
        tools_list = (
            list(raw_tools)
            if isinstance(raw_tools, (list, tuple)) and len(raw_tools) == B
            else [None] * B
        )
        raw_think = batch.get("enable_thinking")
        if isinstance(raw_think, (list, tuple)) and len(raw_think) == B:
            think_list = [
                enable_thinking if value is None else bool(value) for value in raw_think
            ]
        elif isinstance(raw_think, bool):
            think_list = [raw_think] * B
        else:
            think_list = [enable_thinking] * B

        has_per_sample_opts = any(tools_list) or any(
            value is not None for value in think_list
        )
        if not has_per_sample_opts:
            try:
                texts = self.tokenizer.apply_chat_template(
                    messages_list, tokenize=False, add_generation_prompt=True
                )
                if not (
                    isinstance(texts, list)
                    and len(texts) == B
                    and all(isinstance(t, str) for t in texts)
                ):
                    raise TypeError
                ids = self._encode_batch(texts, B)
                if ids is not None:
                    return texts, ids
            except (TypeError, IndexError, KeyError):
                pass

        tpl_kwargs: List[Dict[str, Any]] = []
        texts = []
        for msgs, tools, think in zip(messages_list, tools_list, think_list):
            kw: Dict[str, Any] = {"add_generation_prompt": True}
            if tools:
                kw["tools"] = tools
            if think is not None:
                kw["enable_thinking"] = think
            tpl_kwargs.append(kw)
            texts.append(self.tokenizer.apply_chat_template(msgs, tokenize=False, **kw))

        ids = self._encode_batch(texts, B)
        if ids is None:
            ids = [
                list(self.tokenizer.apply_chat_template(msgs, tokenize=True, **kw))
                for msgs, kw in zip(messages_list, tpl_kwargs)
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
