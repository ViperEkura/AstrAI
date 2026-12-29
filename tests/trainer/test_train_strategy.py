import math
from copy import deepcopy

import pytest
import torch

from astrai.optimization.scheduler import (
    CosineScheduler,
    SchedulerFactory,
    SGDRScheduler,
)


def _stepped_lrs(scheduler, optimizer, n_steps):
    """Return the lr after construction plus each of *n_steps* steps."""
    lrs = list(scheduler.get_last_lr())
    for _ in range(n_steps):
        optimizer.step()
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])
    return lrs


def test_cosine_scheduler_warms_up_then_decays_to_floor():
    """lr ramps linearly to base_lr during warmup, cosine-decays after it,
    and never drops below min_rate * base_lr."""
    base_lr = 0.001
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    scheduler = SchedulerFactory.create(
        "cosine", optimizer, warmup_steps=2, lr_decay_steps=4, min_rate=0.1
    )

    assert isinstance(scheduler, CosineScheduler)
    lrs = _stepped_lrs(scheduler, optimizer, n_steps=7)

    assert lrs[0] == pytest.approx(0.1 * base_lr)  # warmup starts at the floor
    assert lrs[1] == pytest.approx(0.5 * base_lr)  # halfway through warmup
    assert lrs[2] == pytest.approx(base_lr)  # warmup complete
    expected_mid = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * 0.25)))
    assert lrs[3] == pytest.approx(expected_mid)  # quarter into decay
    assert lrs[5] > 0.1 * base_lr  # 3/4 into decay: still annealing smoothly
    assert lrs[6] == pytest.approx(0.1 * base_lr)  # reaches min_rate at decay end
    assert lrs[7] == pytest.approx(0.1 * base_lr)  # stays at the floor
    assert all(lr >= 0.1 * base_lr - 1e-12 for lr in lrs)


def test_cosine_scheduler_anneals_smoothly_without_early_plateau():
    """With min_rate=0.25, decay must stay strictly decreasing until the final step."""
    base_lr = 1.0
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    scheduler = SchedulerFactory.create(
        "cosine", optimizer, warmup_steps=0, lr_decay_steps=12, min_rate=0.25
    )

    lrs = _stepped_lrs(scheduler, optimizer, n_steps=12)
    # Smooth interpolation stays strictly decreasing through the final step
    # rather than clamping flat at 2/3 progress.
    assert lrs[8] > 0.25 * base_lr
    assert lrs[9] > 0.25 * base_lr
    assert lrs[11] > 0.25 * base_lr
    assert all(lrs[i] > lrs[i + 1] for i in range(12))
    assert lrs[12] == pytest.approx(0.25 * base_lr)


def test_cosine_scheduler_decays_to_zero_with_min_rate_zero():
    """min_rate=0 must reach exactly 0.0 at the end of decay, not NaN."""
    base_lr = 0.001
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    scheduler = SchedulerFactory.create(
        "cosine", optimizer, warmup_steps=1, lr_decay_steps=9, min_rate=0.0
    )

    lrs = _stepped_lrs(scheduler, optimizer, n_steps=11)

    assert lrs[10] == 0.0
    assert lrs[11] == 0.0
    assert all(math.isfinite(lr) for lr in lrs)


def test_sgdr_scheduler_restarts_each_cycle():
    """lr anneals within a cycle, then jumps back to base_lr on restart."""
    base_lr = 0.001
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    scheduler = SchedulerFactory.create(
        "sgdr", optimizer, warmup_steps=2, cycle_length=4, t_mult=1, min_rate=0.1
    )

    assert isinstance(scheduler, SGDRScheduler)
    lrs = _stepped_lrs(scheduler, optimizer, n_steps=7)

    assert lrs[2] == pytest.approx(base_lr)  # cycle start
    expected_mid = base_lr * (0.1 + 0.9 * 0.5)  # halfway through the cycle
    assert lrs[4] == pytest.approx(expected_mid)
    assert lrs[5] < lrs[4]  # still annealing at the cycle end
    assert lrs[6] == pytest.approx(base_lr)  # restart: back to full lr


@pytest.mark.parametrize(
    "name, params",
    [
        ("cosine", {"warmup_steps": 2, "lr_decay_steps": 8, "min_rate": 0.1}),
        ("sgdr", {"warmup_steps": 2, "cycle_length": 4, "min_rate": 0.1, "t_mult": 2}),
        (
            "wsd",
            {"warmup_steps": 2, "stable_steps": 4, "decay_steps": 4, "min_rate": 0.1},
        ),
    ],
)
def test_schedule_factory_state_persistence(name, params):
    """Complete schedule state resumes without consuming the supplied dictionary."""
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = SchedulerFactory.create(name, optimizer, **params)
    _stepped_lrs(scheduler, optimizer, n_steps=5)
    state_dict = deepcopy(scheduler.state_dict())
    saved_state = deepcopy(state_dict)
    assert all(state_dict[key] == value for key, value in params.items())

    new_optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    resumed = SchedulerFactory.create(name, new_optimizer, **{key: 1 for key in params})
    new_optimizer.load_state_dict(optimizer.state_dict())
    for _ in range(2):
        resumed.load_state_dict(state_dict)
        assert state_dict == saved_state
        assert resumed.state_dict() == saved_state

    for key in list(params) + (["total_steps"] if name != "sgdr" else []):
        incomplete = {k: v for k, v in saved_state.items() if k != key}
        with pytest.raises(KeyError, match=key):
            resumed.load_state_dict(incomplete)
        assert resumed.state_dict() == saved_state

    assert _stepped_lrs(resumed, new_optimizer, 8) == pytest.approx(
        _stepped_lrs(scheduler, optimizer, 8)
    )


def test_sgdr_rejects_nonpositive_cycle_or_t_mult():
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="cycle_length"):
        SGDRScheduler(optimizer, warmup_steps=2, cycle_length=0)
    with pytest.raises(ValueError, match="t_mult"):
        SGDRScheduler(optimizer, warmup_steps=2, cycle_length=4, t_mult=0)


def test_sgdr_full_warmup_clamps_cycle_length():
    from astrai.config import ComponentSpec, TrainConfig
    from astrai.trainer.components import build_scheduler_component

    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = TrainConfig(
        strategy="seq",
        model=ComponentSpec(type="autoregressive_lm"),
        dataset=ComponentSpec(type="packed"),
        optimizer=ComponentSpec(type="muon_adamw"),
        n_epoch=1,
        batch_per_device=2,
        grad_accum_steps=1,
        scheduler=ComponentSpec(type="sgdr", params={"warmup_ratio": 1.0}),
    )
    scheduler = build_scheduler_component(
        cfg.scheduler, optimizer, dataset_len=8, cfg=cfg
    )
    assert isinstance(scheduler, SGDRScheduler)
    assert scheduler.cycle_length >= 1
    lrs = _stepped_lrs(scheduler, optimizer, n_steps=6)
    assert all(math.isfinite(lr) for lr in lrs)


def test_strategy_hierarchy_keeps_cp_hooks_off_base_and_rl():
    from astrai.trainer.strategy import (
        BaseStrategy,
        DFTStrategy,
        DPOStrategy,
        GRPOStrategy,
        PPOStrategy,
        SEQStrategy,
        SFTStrategy,
        StrategyFactory,
    )

    cp_hooks = (
        "prepare_batch",
        "shard_spec",
        "forward_tokens",
        "reduce_loss",
        "token_loss_output",
    )
    assert "compute_loss_output" in BaseStrategy.__abstractmethods__
    for cls in (BaseStrategy, DPOStrategy, GRPOStrategy, PPOStrategy):
        for hook in cp_hooks:
            assert not hasattr(cls, hook), f"{cls.__name__} should not expose {hook}"
    for cls in (SEQStrategy, SFTStrategy, DFTStrategy):
        for hook in cp_hooks:
            assert callable(getattr(cls, hook)), f"{cls.__name__} missing {hook}"

    expected = {
        "seq",
        "sft",
        "dft",
        "asft",
        "dpo",
        "online_dpo",
        "grpo",
        "online_grpo",
        "online_ppo",
    }
    for name in expected:
        assert StrategyFactory.get_component_class(name) is not None


def test_dpo_strategy_nll_weight_and_reward_telemetry():
    import pytest
    import torch.nn as nn
    import torch.nn.functional as F

    from astrai.trainer.strategy import DPOStrategy

    class TinyLM(nn.Module):
        def __init__(self, vocab: int = 16, hidden: int = 8):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, vocab)

        def forward(self, input_ids, attn_mask=None):
            return {"logits": self.proj(self.emb(input_ids))}

    torch.manual_seed(0)
    model = TinyLM()
    ref = TinyLM()
    ref.load_state_dict(model.state_dict())
    ref.requires_grad_(False)

    batch = {
        "chosen": torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 0]]),
        "rejected": torch.tensor([[1, 2, 6, 7, 0], [2, 3, 8, 9, 10]]),
        "chosen_mask": torch.tensor(
            [[False, False, True, True, True], [False, False, True, True, False]]
        ),
        "rejected_mask": torch.tensor(
            [[False, False, True, True, False], [False, False, True, True, True]]
        ),
    }

    with pytest.raises(ValueError, match="non-negative"):
        DPOStrategy(model, "cpu", ref_model=ref, nll_weight=-0.1)

    base = DPOStrategy(model, "cpu", ref_model=ref, beta=0.1, nll_weight=0.0)
    base_out = base.compute_loss_output(batch)
    assert "nll_loss" not in base_out["metrics"]
    for key in ("chosen_rewards", "rejected_rewards", "reward_margin", "dpo_acc"):
        assert key in base_out["metrics"]
    assert math.isclose(base_out["metrics"]["reward_margin"], 0.0, abs_tol=1e-6)
    assert math.isclose(
        base_out["loss"].item(),
        base_out["metrics"]["dpo_loss"],
        rel_tol=1e-5,
        abs_tol=1e-5,
    )

    # Perturb policy weights so rewards and margin are non-zero.
    with torch.no_grad():
        model.proj.weight.add_(0.1)

    for reduction in ("sum", "mean"):
        rpo = DPOStrategy(
            model, "cpu", ref_model=ref, beta=0.1, reduction=reduction, nll_weight=0.5
        )
        out = rpo.compute_loss_output(batch)
        assert "nll_loss" in out["metrics"]
        assert 0.0 <= out["metrics"]["dpo_acc"] <= 1.0
        assert math.isclose(
            out["metrics"]["reward_margin"],
            out["metrics"]["chosen_rewards"] - out["metrics"]["rejected_rewards"],
            rel_tol=1e-5,
            abs_tol=1e-5,
        )

        logits = model(batch["chosen"][:, :-1])["logits"]
        per_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            batch["chosen"][:, 1:].reshape(-1),
            reduction="none",
        ).view_as(batch["chosen"][:, 1:])
        mask = batch["chosen_mask"][:, 1:].float()
        expected_nll = ((per_tok * mask).sum(dim=-1) / mask.sum(dim=-1)).mean()

        assert math.isclose(
            out["metrics"]["nll_loss"], expected_nll.item(), rel_tol=1e-5, abs_tol=1e-5
        )
        assert math.isclose(
            out["loss"].item(),
            out["metrics"]["dpo_loss"] + 0.5 * expected_nll.item(),
            rel_tol=1e-5,
            abs_tol=1e-5,
        )
