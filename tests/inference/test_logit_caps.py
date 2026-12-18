from collections import OrderedDict

"""Tests for unified LogitCap / BlockCap decoding-time constraints."""

import pytest
import torch

from astrai.inference.caps import (
    BlockCap,
    LogitCap,
    build_closure_caps,
    discover_tag_pairs,
)
from astrai.inference.core.request import Request
from astrai.inference.interface import ExecutionRequest, RequestIdentity
from astrai.inference.types import SamplingParams
from astrai.inference.worker.batch import _build_sampling_batch_info
from astrai.inference.worker.sampler import BlockCapBatchState, apply_logit_caps, sample

VOCAB = 32
EOS = 2
THINK_START = 10
THINK_END = 11
TOOL_START = 12
TOOL_END = 13


def _make_exec_req(
    caps: tuple[LogitCap, ...] = (),
    output_ids: tuple[int, ...] = (),
) -> ExecutionRequest:
    return ExecutionRequest(
        identity=RequestIdentity("req-1", "tok-1"),
        prompt_ids=(1, 3, 4),
        input_token_id=4,
        position=3,
        num_tokens=1,
        phase="decode",
        sampling=SamplingParams(temperature=0.0, caps=caps),
        output_ids=output_ids,
    )


def test_block_cap_validation():
    with pytest.raises(ValueError, match="max_tokens"):
        BlockCap(close_id=THINK_END, max_tokens=-1)
    with pytest.raises(ValueError, match="max_blocks"):
        BlockCap(close_id=THINK_END, max_blocks=-1)


def test_thinking_cap_blocks_eos_and_nested_start_while_open():
    cap = BlockCap(
        open_id=THINK_START,
        close_id=THINK_END,
        starts_open=True,
        max_blocks=1,
        eos_token_ids=(EOS,),
    )
    req = _make_exec_req(caps=(cap,), output_ids=(5, 6, 7))
    logits = torch.zeros(1, VOCAB)
    logits[0, EOS] = 10.0
    logits[0, THINK_START] = 9.0
    logits[0, 5] = 2.0

    masked = apply_logit_caps(logits, [req])
    assert masked[0, EOS] == -float("inf")
    assert masked[0, THINK_START] == -float("inf")
    assert masked[0, THINK_END] == 0.0
    assert sample(masked, temperature=0.0).item() == 5


def test_thinking_cap_forces_close_at_budget():
    cap = BlockCap(
        open_id=THINK_START,
        close_id=THINK_END,
        starts_open=True,
        max_tokens=4,
        max_blocks=1,
        eos_token_ids=(EOS,),
    )
    req = _make_exec_req(caps=(cap,), output_ids=(5, 6, 7, 8))
    logits = torch.arange(VOCAB, dtype=torch.float32).unsqueeze(0)
    logits[0, THINK_END] = -3.0

    masked = apply_logit_caps(logits, [req])
    assert sample(masked, temperature=0.0).item() == THINK_END
    assert sample(masked, temperature=1.0, top_k=0, top_p=1.0).item() == THINK_END


def test_thinking_cap_blocks_reopen_after_max_blocks():
    cap = BlockCap(
        open_id=THINK_START,
        close_id=THINK_END,
        starts_open=True,
        max_blocks=1,
        eos_token_ids=(EOS,),
    )
    req = _make_exec_req(caps=(cap,), output_ids=(5, THINK_END, 6))
    logits = torch.zeros(1, VOCAB)
    logits[0, THINK_START] = 10.0
    logits[0, THINK_END] = 9.0
    logits[0, EOS] = 3.0

    masked = apply_logit_caps(logits, [req])
    assert masked[0, THINK_START] == -float("inf")
    assert masked[0, THINK_END] == -float("inf")
    assert masked[0, EOS] == 3.0
    assert sample(masked, temperature=0.0).item() == EOS


def test_tool_call_cap_lifecycle_and_multiple_blocks():
    cap = BlockCap(
        open_id=TOOL_START,
        close_id=TOOL_END,
        starts_open=False,
        max_tokens=3,
        max_blocks=None,
        eos_token_ids=(EOS,),
    )

    # Before any <tool_call>: stray </tool_call> is masked, EOS and <tool_call> allowed.
    r0 = _make_exec_req(caps=(cap,), output_ids=(5, 6))
    logits = torch.zeros(1, VOCAB)
    m0 = apply_logit_caps(logits, [r0])
    assert m0[0, TOOL_END] == -float("inf")
    assert m0[0, TOOL_START] == 0.0
    assert m0[0, EOS] == 0.0

    # Inside <tool_call>: EOS and nested <tool_call> masked.
    r1 = _make_exec_req(caps=(cap,), output_ids=(5, TOOL_START, 7))
    m1 = apply_logit_caps(logits, [r1])
    assert m1[0, EOS] == -float("inf")
    assert m1[0, TOOL_START] == -float("inf")
    assert m1[0, TOOL_END] == 0.0

    # Budget reached inside <tool_call>: forces </tool_call>.
    r2 = _make_exec_req(caps=(cap,), output_ids=(5, TOOL_START, 7, 8, 9))
    m2 = apply_logit_caps(logits, [r2])
    assert sample(m2, temperature=0.0).item() == TOOL_END

    # After </tool_call>: stray </tool_call> masked again, but second <tool_call> allowed.
    r3 = _make_exec_req(caps=(cap,), output_ids=(5, TOOL_START, 7, TOOL_END))
    m3 = apply_logit_caps(logits, [r3])
    assert m3[0, TOOL_END] == -float("inf")
    assert m3[0, TOOL_START] == 0.0
    assert m3[0, EOS] == 0.0


def test_chained_thinking_and_tool_call_caps():
    think_cap = BlockCap(
        open_id=THINK_START,
        close_id=THINK_END,
        starts_open=True,
        max_tokens=16,
        max_blocks=1,
        eos_token_ids=(EOS,),
    )
    tool_cap = BlockCap(
        open_id=TOOL_START,
        close_id=TOOL_END,
        starts_open=False,
        max_blocks=None,
        eos_token_ids=(EOS,),
    )
    caps = (think_cap, tool_cap)
    logits = torch.zeros(1, VOCAB)

    # During thinking: EOS, <think>, and stray </tool_call> are masked.
    m0 = apply_logit_caps(logits, [_make_exec_req(caps=caps, output_ids=(5,))])
    assert m0[0, EOS] == -float("inf")
    assert m0[0, THINK_START] == -float("inf")
    assert m0[0, TOOL_END] == -float("inf")
    assert m0[0, THINK_END] == 0.0

    # After </think> and inside <tool_call>: <think>, </think>, <tool_call>, EOS masked.
    m1 = apply_logit_caps(
        logits,
        [_make_exec_req(caps=caps, output_ids=(5, THINK_END, 6, TOOL_START, 7))],
    )
    assert m1[0, THINK_START] == -float("inf")
    assert m1[0, THINK_END] == -float("inf")
    assert m1[0, TOOL_START] == -float("inf")
    assert m1[0, EOS] == -float("inf")
    assert m1[0, TOOL_END] == 0.0


def test_custom_logit_cap_protocol():
    class BanTokenCap:
        def __init__(self, banned: int):
            self.banned = banned

        def with_eos(self, eos_token_ids):
            return self

        def apply(self, logits_row, output_ids, filter_value=-float("inf")):
            logits_row[self.banned] = filter_value

    custom = BanTokenCap(7)
    assert isinstance(custom, LogitCap)
    req = _make_exec_req(caps=(custom,))
    logits = torch.zeros(1, VOCAB)
    logits[0, 7] = 10.0
    logits[0, 8] = 1.0
    masked = apply_logit_caps(logits, [req])
    assert sample(masked, temperature=0.0).item() == 8


def test_request_execution_and_batch_meta_for_caps():
    cap = BlockCap(
        open_id=THINK_START, close_id=THINK_END, starts_open=True, max_blocks=1
    )
    req = Request(
        request_id="r1",
        prompt_ids=[1, 2, 3],
        max_tokens=32,
        sampling=SamplingParams(caps=(cap,)),
    )
    req.output_ids.extend([5, 6])
    ex = req.execution(phase="decode", position=5, num_tokens=1)
    assert ex.output_ids == (5, 6)

    plain = Request(request_id="r2", prompt_ids=[1, 2, 3], max_tokens=32)
    plain.output_ids.extend([5, 6])
    ex_plain = plain.execution(phase="decode", position=5, num_tokens=1)
    assert ex_plain.output_ids == ()

    info_plain = _build_sampling_batch_info([ex_plain], "cpu")
    assert info_plain.meta.has_caps is False
    info_mixed = _build_sampling_batch_info([ex_plain, ex], "cpu")
    assert info_mixed.meta.has_caps is True


def test_block_cap_with_eos_preserves_explicit_and_fills_empty():
    cap = BlockCap(close_id=THINK_END)
    bound = cap.with_eos((EOS,))
    assert bound.eos_token_ids == (EOS,)
    assert bound.with_eos((99,)).eos_token_ids == (EOS,)


def test_discover_tag_pairs_and_build_closure_caps():
    class FakeTokenizer:
        def get_added_vocab(self):
            return {
                "<|im_start|>": 100,
                "<|im_end|>": 101,
                "<think>": 110,
                "</think>": 111,
                "<tool_call>": 112,
                "</tool_call>": 113,
                "<search>": 114,
                "</search>": 115,
                "<orphan>": 116,
            }

    pairs = discover_tag_pairs(FakeTokenizer())
    assert pairs == {
        "think": (110, 111),
        "tool_call": (112, 113),
        "search": (114, 115),
    }

    # Earlier user turn contains an unclosed <tool_call>, but assistant turn only opens <think>.
    prompt_ids = [100, 1, 112, 2, 101, 100, 3, 110]
    caps = build_closure_caps(
        pairs,
        prompt_ids,
        im_start_id=100,
        budgets={"think": 64, "search": 32},
    )
    by_close = {c.close_id: c for c in caps}
    assert by_close[111] == BlockCap(
        open_id=110, close_id=111, starts_open=True, max_tokens=64, max_blocks=1
    )
    assert by_close[113] == BlockCap(
        open_id=112, close_id=113, starts_open=False, max_tokens=None, max_blocks=None
    )
    assert by_close[115] == BlockCap(
        open_id=114, close_id=115, starts_open=False, max_tokens=32, max_blocks=None
    )


def test_block_cap_batch_state_and_apply_logit_caps_match_scalar():
    think_cap = BlockCap(
        open_id=THINK_START,
        close_id=THINK_END,
        starts_open=True,
        max_tokens=3,
        max_blocks=1,
        eos_token_ids=(EOS,),
    )
    tool_cap = BlockCap(
        open_id=TOOL_START,
        close_id=TOOL_END,
        starts_open=False,
        max_tokens=2,
        max_blocks=None,
        eos_token_ids=(EOS,),
    )
    histories = [
        [],
        [5, THINK_END],
        [],
    ]
    cap_lists = [
        (think_cap, tool_cap),
        (think_cap, tool_cap),
        (),
    ]
    step_tokens = [
        [5, TOOL_START, 7],
        [6, 8, 9],
        [7, 9, 4],
        [THINK_END, TOOL_END, 5],
        [TOOL_START, TOOL_START, 6],
        [8, 9, 7],
        [TOOL_END, TOOL_END, 8],
    ]

    reqs0 = [
        _make_exec_req(caps=c, output_ids=tuple(h))
        for c, h in zip(cap_lists, histories)
    ]
    state = BlockCapBatchState.from_requests(reqs0, "cpu", VOCAB)
    assert state is not None

    torch.manual_seed(0)
    for step_idx, next_toks in enumerate(step_tokens):
        reqs = [
            _make_exec_req(caps=c, output_ids=tuple(h))
            for c, h in zip(cap_lists, histories)
        ]
        logits = torch.randn(3, VOCAB)
        ref = logits.clone()
        for row, req in enumerate(reqs):
            for cap in req.sampling.caps:
                cap.apply(ref[row], req.output_ids)
        assert torch.equal(state.apply(logits), ref), f"state mismatch at {step_idx}"
        assert torch.equal(apply_logit_caps(logits, reqs), ref), (
            f"fn mismatch at {step_idx}"
        )

        state.advance(torch.tensor(next_toks, dtype=torch.long))
        for h, tok in zip(histories, next_toks):
            h.append(tok)


def test_sampling_meta_distinguishes_block_cap_and_custom_cap():
    class CustomCap:
        def with_eos(self, eos_token_ids):
            return self

        def apply(self, logits_row, output_ids, filter_value=-float("inf")):
            logits_row[0] = filter_value

    r_block = _make_exec_req(caps=(BlockCap(close_id=THINK_END),))
    r_custom = _make_exec_req(caps=(CustomCap(),))

    info_block = _build_sampling_batch_info([r_block], "cpu")
    assert info_block.meta.has_caps is True
    assert info_block.meta.has_custom_caps is False

    info_custom = _build_sampling_batch_info([r_block, r_custom], "cpu")
    assert info_custom.meta.has_caps is True
    assert info_custom.meta.has_custom_caps is True


def test_block_cap_min_budget_remaining_skips_until_due():
    # Starts open with budget=3 -> remaining=3
    cap_open = BlockCap(
        open_id=THINK_START, close_id=THINK_END, starts_open=True, max_tokens=3
    )
    req_open = _make_exec_req(caps=(cap_open,), output_ids=())
    state = BlockCapBatchState.from_requests([req_open], "cpu", VOCAB)
    assert state is not None
    assert state._min_budget_remaining == 3
    for _ in range(3):
        state.advance(torch.tensor([5], dtype=torch.long))
    assert state._min_budget_remaining == 0
    logits = torch.zeros(1, VOCAB)
    logits[0, THINK_END] = 2.0
    out = state.apply(logits)
    assert out[0, THINK_END].item() == 2.0
    assert torch.isneginf(out[0, 5])

    # Starts closed with budget=2 -> remaining=3 (1 step to open + 2 tokens)
    cap_closed = BlockCap(
        open_id=TOOL_START, close_id=TOOL_END, starts_open=False, max_tokens=2
    )
    req_closed = _make_exec_req(caps=(cap_closed,), output_ids=())
    state_c = BlockCapBatchState.from_requests([req_closed], "cpu", VOCAB)
    assert state_c is not None
    assert state_c._min_budget_remaining == 3
    state_c.advance(torch.tensor([TOOL_START], dtype=torch.long))
    state_c.advance(torch.tensor([5], dtype=torch.long))
    assert state_c._min_budget_remaining == 1
    logits_c = torch.zeros(1, VOCAB)
    logits_c[0, TOOL_END] = 1.5
    assert state_c.apply(logits_c)[0, 5].item() == 0.0
    state_c.advance(torch.tensor([6], dtype=torch.long))
    assert state_c._min_budget_remaining == 0
    out_c = state_c.apply(logits_c)
    assert out_c[0, TOOL_END].item() == 1.5
    assert torch.isneginf(out_c[0, 5])

    # Zero budget forces close immediately
    cap_zero = BlockCap(close_id=THINK_END, starts_open=True, max_tokens=0)
    state_z = BlockCapBatchState.from_requests(
        [_make_exec_req(caps=(cap_zero,))], "cpu", VOCAB
    )
    assert state_z is not None and state_z._min_budget_remaining == 0
    assert torch.isneginf(state_z.apply(torch.zeros(1, VOCAB))[0, 5])

    # Bounded host cache increments and evicts
    cache = OrderedDict()

    r1 = _make_exec_req(caps=(cap_open,), output_ids=(5, 6))
    BlockCapBatchState.from_requests(
        [r1], "cpu", VOCAB, host_cache=cache, max_cache_entries=2
    )
    assert cache[r1.identity] == (2, ((True, 2, 0),))
    r1_next = _make_exec_req(caps=(cap_open,), output_ids=(5, 6, THINK_END))
    object.__setattr__(r1_next, "identity", r1.identity)
    BlockCapBatchState.from_requests(
        [r1_next], "cpu", VOCAB, host_cache=cache, max_cache_entries=2
    )
    assert cache[r1.identity] == (3, ((False, 0, 1),))
    r2 = _make_exec_req(caps=(cap_open,), output_ids=())
    object.__setattr__(r2, "identity", type(r1.identity)("req-2", "tok-2"))
    r3 = _make_exec_req(caps=(cap_open,), output_ids=())
    object.__setattr__(r3, "identity", type(r1.identity)("req-3", "tok-3"))
    BlockCapBatchState.from_requests(
        [r2, r3], "cpu", VOCAB, host_cache=cache, max_cache_entries=2
    )
    assert len(cache) == 2 and r1.identity not in cache


def test_apply_logit_caps_in_place_and_mixed_custom_cap():
    class MaskZero:
        def with_eos(self, eos_token_ids):
            return self

        def apply(self, logits_row, output_ids, filter_value=-float("inf")):
            logits_row[0] = filter_value

    cap = BlockCap(
        open_id=THINK_START, close_id=THINK_END, starts_open=True, eos_token_ids=(EOS,)
    )
    reqs = [
        _make_exec_req(caps=(cap,)),
        _make_exec_req(caps=(cap, MaskZero())),
    ]
    logits = torch.ones(2, VOCAB)
    ref = logits.clone()
    out_copy = apply_logit_caps(logits, reqs)
    assert torch.equal(logits, ref)  # default in_place=False

    out_ip = apply_logit_caps(logits, reqs, in_place=True)
    assert out_ip.data_ptr() == logits.data_ptr()
    assert torch.equal(out_ip, out_copy)
    assert torch.isneginf(out_ip[0, EOS]) and out_ip[0, 0].item() == 1.0
    assert torch.isneginf(out_ip[1, EOS]) and torch.isneginf(out_ip[1, 0])
