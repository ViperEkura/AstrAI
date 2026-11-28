"""Behavioral tests for the sampling entry point."""

from unittest.mock import patch

import pytest
import torch

from astrai.inference.worker.sample import SamplingMeta, sample


def test_sample_return_logprobs_greedy_path():
    """Greedy decode (temperature 0) also returns logprobs."""
    logits = torch.tensor([[1.0, 5.0, 2.0]])
    tokens, logprobs = sample(logits, temperature=0.0, return_logprobs=True)
    assert tokens[0].item() == 1
    # log p(token=1) should equal log_softmax(logits)[1]
    expected = torch.log_softmax(logits.float(), dim=-1)[0, 1]
    assert torch.allclose(logprobs[0], expected, atol=1e-5)


def test_sample_return_logprobs_matches_manual_computation():
    """Score the selected token before nucleus truncation."""
    torch.manual_seed(1)
    logits = torch.randn(2, 30)
    tokens, logprobs = sample(logits, temperature=0.7, top_p=0.95, return_logprobs=True)
    expected = torch.gather(
        torch.log_softmax(logits.float() / 0.7, dim=-1),
        -1,
        tokens.unsqueeze(-1),
    ).squeeze(-1)
    assert torch.allclose(logprobs, expected, atol=1e-5)


def test_greedy_respects_frequency_penalty():
    """temperature=0 must not silently skip the frequency penalty."""
    torch.manual_seed(0)
    logits = torch.tensor([[5.0, 4.0, 3.0]])

    plain = sample(logits.clone(), temperature=0.0)
    assert plain.tolist() == [0]

    penalized = sample(
        logits.clone(),
        temperature=0.0,
        frequency_penalty=2.0,
        frequency_counts=torch.tensor([[4.0, 0.0, 0.0]]),
    )
    # Token 0 saw four occurrences: 5 - 2*4 < 4, so the argmax flips.
    assert penalized.tolist() == [1]


def test_seeded_sampling_is_independent_of_global_rng_and_order():
    logits = torch.randn(4, 128)
    seeds = [11, 22, 33, 44]
    before = torch.get_rng_state()
    tokens, logprobs = sample(logits.clone(), seeds=seeds, return_logprobs=True)
    assert torch.equal(before, torch.get_rng_state())
    torch.manual_seed(999)
    order = [3, 1, 0, 2]
    other, other_logprobs = sample(
        logits[order].clone(), seeds=[seeds[i] for i in order], return_logprobs=True
    )
    assert torch.equal(other, tokens[order])
    torch.testing.assert_close(other_logprobs, logprobs[order])
    single = sample(logits[2:3].clone(), seeds=[33])
    assert single.item() == tokens[2].item()


def test_seeded_sampling_draws_the_batch_without_per_row_generators():
    logits = torch.randn(8, 64)
    with patch("torch.Generator", side_effect=AssertionError("per-row generator")):
        tokens = sample(
            logits.clone(), temperature=0.7, top_p=0.9, seeds=list(range(8))
        )
    assert tokens.shape == (8,)


def test_seeded_sampling_matches_the_filtered_distribution():
    row = torch.randn(1, 16) * 2
    n = 50000
    tokens = sample(
        row.expand(n, -1).clone(), temperature=0.7, top_p=0.9, seeds=list(range(n))
    )
    filtered = []

    def draw(probabilities, num_samples):
        filtered.append(probabilities.double())
        return probabilities.argmax(-1, keepdim=True)

    with patch("torch.multinomial", side_effect=draw):
        sample(row.clone(), temperature=0.7, top_p=0.9)
    expected = filtered[0][0]
    observed = torch.bincount(tokens, minlength=16).double() / n
    assert observed[expected == 0].sum() == 0
    assert 0.5 * (observed - expected).abs().sum() < 0.02


@pytest.mark.parametrize("meta_cached", [False, True])
def test_per_row_filters_penalties_and_logprobs(meta_cached):
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
    counts = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    captured = []

    def draw(probabilities, num_samples):
        captured.append(probabilities.clone())
        return probabilities.argmax(-1, keepdim=True)

    with patch("torch.multinomial", side_effect=draw):
        tokens, logprobs = sample(
            logits.clone(),
            temperature=torch.tensor([0.5, 1.0]),
            top_k=torch.tensor([2, 0]),
            top_p=torch.tensor([1.0, 0.0]),
            frequency_penalty=torch.tensor([1.0, -1.0]),
            frequency_counts=counts,
            return_logprobs=True,
            meta=SamplingMeta(False, True, 2, True, True, False)
            if meta_cached
            else None,
        )
    torch.testing.assert_close(
        counts, torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    )
    # Top-k preserves ties at the cutoff: all three first-row candidates remain.
    expected = torch.softmax(
        torch.tensor(
            [
                [6.0, 8.0, 6.0, -float("inf")],
                [-float("inf"), -float("inf"), -float("inf"), 5.0],
            ]
        ),
        -1,
    )
    torch.testing.assert_close(captured[0], expected)
    scores = (logits - counts * torch.tensor([[1.0], [-1.0]])) / torch.tensor(
        [[0.5], [1.0]]
    )
    torch.testing.assert_close(
        logprobs, scores.log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1)
    )


def test_seed_count_must_match_batch():
    with pytest.raises(ValueError, match="seeds"):
        sample(torch.zeros(2, 4), seeds=[1])


@pytest.mark.parametrize("top_k", [0, 1])
def test_temperature_logprobs_score_before_truncation(top_k):
    logits = torch.tensor([[2.25, 1.5, -0.5], [-1.0, 0.5, 0.75]], dtype=torch.bfloat16)
    temperatures = torch.tensor([0.8, 1.25])
    tokens, actual = sample(
        logits.clone(),
        temperature=temperatures,
        top_k=top_k,
        return_logprobs=True,
        seeds=[3, 7],
    )
    expected = (logits.float() / temperatures[:, None]).log_softmax(-1)
    torch.testing.assert_close(actual, expected.gather(1, tokens[:, None]).squeeze(1))


def test_zero_temperature_row_reports_raw_score_in_a_mixed_batch():
    logits = torch.tensor([[5, 4, 4], [1, 2, 3]], dtype=torch.bfloat16)
    kwargs = dict(
        temperature=torch.tensor([0.0, 0.5]),
        top_p=torch.tensor([0.0, 1.0]),
        frequency_penalty=1.0,
        frequency_counts=torch.tensor([[3, 0, 0], [0, 0, 2]]),
        seeds=[3, 7],
    )
    tokens, scores = sample(logits.clone(), return_logprobs=True, **kwargs)
    torch.testing.assert_close(tokens, sample(logits.clone(), **kwargs))
    assert tokens[0].item() == 1
    expected = torch.stack(
        (logits[0].float(), torch.tensor([2.0, 4.0, 2.0]))
    ).log_softmax(-1)
    torch.testing.assert_close(scores, expected.gather(1, tokens[:, None]).squeeze(1))


def test_return_logprobs_requires_bool():
    with pytest.raises(TypeError, match="return_logprobs must be a bool"):
        sample(torch.zeros(1, 3), return_logprobs="temperature")


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_compact_topk_topp_matches_full_vocab_seeded_and_ties(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(77)
    vocab = 512
    logits = torch.randn(4, vocab, device=device, dtype=torch.bfloat16)
    # Introduce explicit ties at the top-k cutoff on row 0.
    top_vals = torch.topk(logits[0].float(), 5).values
    logits[0, 100:104] = top_vals[-1].to(logits.dtype)
    temps = torch.tensor([0.8, 0.0, 1.0, 0.7], device=device)
    top_ks = torch.tensor([5, 10, 20, 1], device=device, dtype=torch.int32)
    top_ps = torch.tensor([0.95, 0.9, 1.0, 0.0], device=device)
    seeds = [101, 202, 303, 404]

    # Full-vocab reference via explicit all_top_k_positive=False.
    full_meta = SamplingMeta(False, True, 20, True, False, True, False)
    ref_tokens, ref_lp = sample(
        logits.clone(),
        temperature=temps,
        top_k=top_ks,
        top_p=top_ps,
        return_logprobs=True,
        meta=full_meta,
        seeds=seeds,
    )

    with patch("torch.sort", side_effect=AssertionError("full-vocab sort")):
        compact_tokens, compact_lp = sample(
            logits.clone(),
            temperature=temps,
            top_k=top_ks,
            top_p=top_ps,
            return_logprobs=True,
            seeds=seeds,
        )

    assert torch.equal(compact_tokens, ref_tokens)
    torch.testing.assert_close(compact_lp, ref_lp, atol=1e-5, rtol=1e-5)


def test_compact_topk_preserves_batch_order_and_single_row_invariance():
    torch.manual_seed(91)
    logits = torch.randn(4, 512, dtype=torch.bfloat16)
    seeds = [11, 22, 33, 44]
    tokens, lps = sample(
        logits.clone(),
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        return_logprobs=True,
        seeds=seeds,
    )
    order = [2, 0, 3, 1]
    reordered, reordered_lps = sample(
        logits[order].clone(),
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        return_logprobs=True,
        seeds=[seeds[i] for i in order],
    )
    assert torch.equal(reordered, tokens[order])
    torch.testing.assert_close(reordered_lps, lps[order])
    single = sample(
        logits[3:4].clone(), temperature=0.8, top_k=16, top_p=0.9, seeds=[44]
    )
    assert single.item() == tokens[3].item()


def test_compact_topk_respects_custom_filter_value_fallback():
    logits = torch.randn(2, 512)
    # Non -inf filter_value must fall back to full-vocab masking.
    tokens = sample(
        logits.clone(),
        temperature=1.0,
        top_k=8,
        top_p=0.9,
        filter_value=-10.0,
        seeds=[1, 2],
    )
    assert tokens.shape == (2,)
