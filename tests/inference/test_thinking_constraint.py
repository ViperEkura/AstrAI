"""Tests for ThinkingConstraint decoding-time closure and budget forcing."""

import pytest
import torch

from astrai.inference.core.request import Request
from astrai.inference.interface import ExecutionRequest, RequestIdentity
from astrai.inference.types import SamplingParams, ThinkingConstraint
from astrai.inference.worker.batch import _build_sampling_batch_info
from astrai.inference.worker.sampler import apply_thinking_constraints, sample

THINK_START = 10
THINK_END = 11
EOS = 2


def _make_exec_req(
    *,
    thinking: ThinkingConstraint | None,
    in_thinking: bool = False,
    thinking_steps: int = 0,
    temperature: float = 0.0,
) -> ExecutionRequest:
    return ExecutionRequest(
        identity=RequestIdentity("req-1", "inc-1"),
        prompt_ids=(1, 3, 4),
        input_token_id=4,
        position=3,
        num_tokens=1,
        phase="decode",
        sampling=SamplingParams(temperature=temperature, thinking=thinking),
        in_thinking=in_thinking,
        thinking_steps=thinking_steps,
    )


def test_thinking_constraint_validates_budget():
    with pytest.raises(ValueError, match="max_thinking_tokens"):
        ThinkingConstraint(think_end_id=THINK_END, max_thinking_tokens=-1)


def test_masks_eos_and_nested_think_before_closure():
    tc = ThinkingConstraint(
        think_end_id=THINK_END,
        think_start_id=THINK_START,
        eos_token_ids=(EOS,),
    )
    req = _make_exec_req(thinking=tc, in_thinking=True, thinking_steps=5)
    # EOS has the highest raw logit, followed by THINK_START, then normal token 7.
    logits = torch.zeros(1, 32)
    logits[0, EOS] = 10.0
    logits[0, THINK_START] = 8.0
    logits[0, 7] = 3.0

    masked = apply_thinking_constraints(logits, [req])
    assert masked[0, EOS] == float("-inf")
    assert masked[0, THINK_START] == float("-inf")
    assert masked[0, THINK_END] == 0.0
    # Original tensor is not mutated.
    assert logits[0, EOS] == 10.0

    tok = sample(masked, temperature=0.0)
    assert int(tok[0]) == 7


def test_budget_forcing_forces_think_end_at_limit():
    tc = ThinkingConstraint(
        think_end_id=THINK_END,
        think_start_id=THINK_START,
        eos_token_ids=(EOS,),
        max_thinking_tokens=16,
    )
    req = _make_exec_req(thinking=tc, in_thinking=True, thinking_steps=16)
    logits = torch.zeros(1, 32)
    logits[0, 5] = 20.0
    logits[0, THINK_END] = -2.0

    masked = apply_thinking_constraints(logits, [req])
    assert torch.isfinite(masked[0]).sum().item() == 1
    assert masked[0, THINK_END] == -2.0

    tok = sample(masked, temperature=0.0)
    assert int(tok[0]) == THINK_END


def test_post_closure_masks_think_tags_and_allows_eos():
    tc = ThinkingConstraint(
        think_end_id=THINK_END,
        think_start_id=THINK_START,
        eos_token_ids=(EOS,),
        max_thinking_tokens=16,
    )
    req = _make_exec_req(thinking=tc, in_thinking=False, thinking_steps=0)
    logits = torch.zeros(1, 32)
    logits[0, THINK_START] = 12.0
    logits[0, THINK_END] = 11.0
    logits[0, EOS] = 5.0

    masked = apply_thinking_constraints(logits, [req])
    assert masked[0, THINK_START] == float("-inf")
    assert masked[0, THINK_END] == float("-inf")
    assert masked[0, EOS] == 5.0

    tok = sample(masked, temperature=0.0)
    assert int(tok[0]) == EOS


def test_request_execution_tracks_thinking_state_transitions():
    tc = ThinkingConstraint(
        think_end_id=THINK_END,
        think_start_id=THINK_START,
        eos_token_ids=(EOS,),
        max_thinking_tokens=10,
    )
    req = Request(
        request_id="r1",
        prompt_ids=[1, 3, THINK_START],
        max_tokens=64,
        sampling=SamplingParams(temperature=0.0, thinking=tc),
        eos_token_ids=[EOS],
    )

    ex0 = req.execution("prefill", 0, 3)
    assert ex0.in_thinking is True
    assert ex0.thinking_steps == 0

    req.output_ids.extend([5, 6, 7])
    ex1 = req.execution("decode", 3, 1)
    assert ex1.in_thinking is True
    assert ex1.thinking_steps == 3

    req.output_ids.append(THINK_END)
    ex2 = req.execution("decode", 4, 1)
    assert ex2.in_thinking is False
    assert ex2.thinking_steps == 0


def test_sampling_batch_info_sets_has_thinking():
    tc = ThinkingConstraint(think_end_id=THINK_END, eos_token_ids=(EOS,))
    r_plain = _make_exec_req(thinking=None)
    r_think = _make_exec_req(thinking=tc, in_thinking=True, thinking_steps=1)

    info_plain = _build_sampling_batch_info([r_plain], torch.device("cpu"))
    assert info_plain.meta.has_thinking is False

    info_mixed = _build_sampling_batch_info([r_plain, r_think], torch.device("cpu"))
    assert info_mixed.meta.has_thinking is True
