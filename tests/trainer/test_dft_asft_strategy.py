"""Unit and integration tests for DFT and ASFT training strategies."""

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from click.testing import CliRunner

from astrai.config import (
    STRATEGY_CAPABILITIES,
    CheckpointConfig,
    ComponentSpec,
    TrainConfig,
)
from astrai.data import DatasetFactory
from astrai.model.automodel import ModelFactory
from astrai.parallel import LossReduction
from astrai.serialization import save_bin
from astrai.trainer import Trainer
from astrai.trainer.strategy import ASFTStrategy, DFTStrategy
from scripts.tools import train as train_module
from tests.support.models import make_rollout_config


class _TinyLM(nn.Module):
    """Minimal LM supporting both standard logits and ``skip_lm_head`` paths."""

    def __init__(self, vocab: int = 23, hidden: int = 12, bias: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=bias)

    def forward(
        self,
        input_ids,
        position_ids=None,
        input_mask=None,
        cu_seqlens=None,
        skip_lm_head: bool = False,
        return_lm_head_weight: bool = False,
    ):
        hidden = torch.tanh(self.proj(self.embed(input_ids)))
        if skip_lm_head:
            out = {"hidden_states": hidden}
            if return_lm_head_weight:
                out["lm_head_weight"] = self.lm_head.weight
                if self.lm_head.bias is not None:
                    out["lm_head_bias"] = self.lm_head.bias
            return out
        return {"logits": self.lm_head(hidden)}


def _make_batch(vocab: int = 23):
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8, 9]]),
        "target_ids": torch.tensor([[2, 3, 4, 5, 6, 7, -100], [4, 5, 6, 7, 8, 9, 10]]),
        "position_ids": torch.tensor([[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 0, 1, 2, 3]]),
        "loss_mask": torch.tensor(
            [
                [False, False, True, True, True, True, False],
                [False, True, True, False, True, True, True],
            ]
        ),
    }


def test_dft_loss_and_stop_gradient_exact_match():
    """DFT computes -sg(p_t)*log(p_t) over valid tokens with true stop-gradient."""
    torch.manual_seed(42)
    model = _TinyLM()
    batch = _make_batch()

    strategy = DFTStrategy(model, "cpu", loss_backend="torch", loss_chunk_size=3)
    out = strategy.compute_loss_output(batch)
    out["loss"].backward()

    actual_grads = {
        name: param.grad.detach().clone() for name, param in model.named_parameters()
    }

    # Reference implementation on exact valid tokens.
    model.zero_grad()
    logits = model(batch["input_ids"])["logits"].float()
    targets = batch["target_ids"].masked_fill(~batch["loss_mask"], -100)
    valid = targets != -100
    log_probs = F.log_softmax(logits[valid], dim=-1)
    target_lp = log_probs.gather(-1, targets[valid].unsqueeze(-1)).squeeze(-1)
    prob_sg = target_lp.detach().exp()
    expected_dft = (prob_sg * (-target_lp)).mean()
    expected_ce = (-target_lp).detach().mean()
    expected_w = prob_sg.mean()
    expected_dft.backward()

    assert out["normalizer"] == float(valid.sum().item())
    assert math.isclose(
        out["loss"].item(), expected_dft.item(), rel_tol=1e-6, abs_tol=1e-6
    )
    assert math.isclose(
        out["metrics"]["task_loss"], expected_dft.item(), rel_tol=1e-6, abs_tol=1e-6
    )
    assert math.isclose(
        out["metrics"]["ce_loss"], expected_ce.item(), rel_tol=1e-6, abs_tol=1e-6
    )
    assert math.isclose(
        out["metrics"]["dft_weight_mean"], expected_w.item(), rel_tol=1e-6, abs_tol=1e-6
    )
    for name, param in model.named_parameters():
        assert torch.allclose(actual_grads[name], param.grad, rtol=1e-5, atol=1e-6)

    # Confirm gradient differs from the buggy non-detached p_t * (-log p_t) form.
    model.zero_grad()
    logits2 = model(batch["input_ids"])["logits"].float()
    lp2 = (
        F.log_softmax(logits2[valid], dim=-1)
        .gather(-1, targets[valid].unsqueeze(-1))
        .squeeze(-1)
    )
    non_sg_loss = (lp2.exp() * (-lp2)).mean()
    non_sg_loss.backward()
    assert not torch.allclose(
        actual_grads["lm_head.weight"], model.lm_head.weight.grad, atol=1e-4
    )


def test_dft_chunked_linear_backend_matches_torch_gradients():
    """Chunked ``cuda_linear_ce`` fallback matches ``torch`` loss and gradients."""
    torch.manual_seed(7)
    model_torch = _TinyLM()
    model_chunked = copy.deepcopy(model_torch)
    batch = _make_batch()

    out_torch = DFTStrategy(
        model_torch, "cpu", loss_backend="torch", loss_chunk_size=3
    ).compute_loss_output(batch)
    out_torch["loss"].backward()

    out_chunked = DFTStrategy(
        model_chunked, "cpu", loss_backend="cuda_linear_ce", loss_chunk_size=3
    ).compute_loss_output(batch)
    out_chunked["loss"].backward()

    assert out_torch["normalizer"] == out_chunked["normalizer"]
    for key in ("loss", "task_loss", "ce_loss", "dft_weight_mean"):
        assert math.isclose(
            out_torch["metrics"][key],
            out_chunked["metrics"][key],
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
    for (n1, p1), (_, p2) in zip(
        model_torch.named_parameters(), model_chunked.named_parameters(), strict=True
    ):
        assert torch.allclose(p1.grad, p2.grad, rtol=1e-5, atol=1e-6), n1


@pytest.mark.parametrize("kl_type", ["forward", "reverse"])
@pytest.mark.parametrize("loss_backend", ["torch", "cuda_linear_ce"])
def test_asft_kl_objectives_and_gradients(kl_type, loss_backend):
    """ASFT matches DFT + kl_coef * KL(ref, policy) for forward and reverse KL."""
    torch.manual_seed(11)
    model = _TinyLM()
    ref = copy.deepcopy(model)
    ref.requires_grad_(False)
    ref.eval()
    batch = _make_batch()

    # Identical policy and ref -> KL == 0 and loss == DFT loss.
    same_strat = ASFTStrategy(
        model,
        "cpu",
        ref_model=ref,
        kl_coef=0.1,
        kl_type=kl_type,
        loss_backend=loss_backend,
        loss_chunk_size=3,
    )
    same_out = same_strat.compute_loss_output(batch)
    assert math.isclose(same_out["metrics"]["kl_loss"], 0.0, abs_tol=1e-6)
    assert math.isclose(
        same_out["metrics"]["task_loss"],
        same_out["metrics"]["dft_loss"],
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    # Perturb policy so KL > 0 and verify exact loss + gradients.
    with torch.no_grad():
        model.lm_head.weight.add_(0.25 * torch.randn_like(model.lm_head.weight))

    model.zero_grad()
    strat = ASFTStrategy(
        model,
        "cpu",
        ref_model=ref,
        kl_coef=0.2,
        kl_type=kl_type,
        loss_backend=loss_backend,
        loss_chunk_size=3,
    )
    out = strat.compute_loss_output(batch)
    out["loss"].backward()
    actual_grads = {
        name: param.grad.detach().clone() for name, param in model.named_parameters()
    }
    assert all(p.grad is None for p in ref.parameters())

    # Exact reference computation.
    model.zero_grad()
    targets = batch["target_ids"].masked_fill(~batch["loss_mask"], -100)
    valid = targets != -100
    log_q = F.log_softmax(model(batch["input_ids"])["logits"].float()[valid], dim=-1)
    with torch.no_grad():
        log_p = F.log_softmax(ref(batch["input_ids"])["logits"].float()[valid], dim=-1)
    target_lp = log_q.gather(-1, targets[valid].unsqueeze(-1)).squeeze(-1)
    exp_dft = (target_lp.detach().exp() * (-target_lp)).mean()
    if kl_type == "forward":
        exp_kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
    else:
        exp_kl = (log_q.exp() * (log_q - log_p)).sum(dim=-1).mean()
    exp_total = exp_dft + 0.2 * exp_kl
    exp_total.backward()

    assert out["metrics"]["kl_loss"] > 0.0
    assert math.isclose(
        out["metrics"]["dft_loss"], exp_dft.item(), rel_tol=1e-5, abs_tol=1e-6
    )
    assert math.isclose(
        out["metrics"]["kl_loss"], exp_kl.item(), rel_tol=1e-5, abs_tol=1e-6
    )
    assert math.isclose(
        out["loss"].item(), exp_total.item(), rel_tol=1e-5, abs_tol=1e-6
    )
    for name, param in model.named_parameters():
        assert torch.allclose(actual_grads[name], param.grad, rtol=1e-5, atol=1e-6), (
            name
        )


def test_asft_forward_and_reverse_kl_have_distinct_gradients():
    """Forward KL and reverse KL produce different updates when policy != ref."""
    torch.manual_seed(19)
    model_f = _TinyLM()
    ref = copy.deepcopy(model_f)
    ref.requires_grad_(False)
    with torch.no_grad():
        model_f.lm_head.weight.add_(0.4 * torch.randn_like(model_f.lm_head.weight))
    model_r = copy.deepcopy(model_f)
    batch = _make_batch()

    ASFTStrategy(model_f, "cpu", ref_model=ref, kl_coef=0.5, kl_type="forward")(batch)[
        "loss"
    ].backward()
    ASFTStrategy(model_r, "cpu", ref_model=ref, kl_coef=0.5, kl_type="reverse")(batch)[
        "loss"
    ].backward()
    assert not torch.allclose(
        model_f.lm_head.weight.grad, model_r.lm_head.weight.grad, atol=1e-4
    )


def test_asft_kl_coef_zero_matches_dft_gradients_and_logs_kl():
    """kl_coef=0 produces pure DFT gradients while still reporting KL drift."""
    torch.manual_seed(23)
    model_a = _TinyLM()
    ref = copy.deepcopy(model_a)
    ref.requires_grad_(False)
    with torch.no_grad():
        model_a.lm_head.weight.add_(0.3 * torch.randn_like(model_a.lm_head.weight))
    model_d = copy.deepcopy(model_a)
    batch = _make_batch()

    out_a = ASFTStrategy(model_a, "cpu", ref_model=ref, kl_coef=0.0)(batch)
    out_a["loss"].backward()
    out_d = DFTStrategy(model_d, "cpu")(batch)
    out_d["loss"].backward()

    assert out_a["metrics"]["kl_loss"] > 0.0
    assert math.isclose(out_a["loss"].item(), out_d["loss"].item(), rel_tol=1e-6)
    for (_, pa), (_, pd) in zip(
        model_a.named_parameters(), model_d.named_parameters(), strict=True
    ):
        assert torch.allclose(pa.grad, pd.grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("loss_backend", ["torch", "cuda_linear_ce"])
def test_dft_and_asft_handle_all_masked_batches(loss_backend):
    """Empty loss_mask yields finite zero loss, normalizer 0, and clean backward."""
    torch.manual_seed(5)
    model = _TinyLM()
    ref = copy.deepcopy(model)
    ref.requires_grad_(False)
    batch = _make_batch()
    batch["loss_mask"] = torch.zeros_like(batch["loss_mask"])

    for strat in (
        DFTStrategy(model, "cpu", loss_backend=loss_backend),
        ASFTStrategy(model, "cpu", ref_model=ref, loss_backend=loss_backend),
    ):
        model.zero_grad()
        out = strat.compute_loss_output(batch)
        assert out["normalizer"] == 0.0
        assert out["loss"].item() == 0.0
        assert math.isfinite(out["loss"].item())
        out["loss"].backward()


def test_dft_and_asft_validation_and_capabilities():
    model = _TinyLM()
    ref = copy.deepcopy(model)

    assert STRATEGY_CAPABILITIES["dft"].reference_model is False
    assert STRATEGY_CAPABILITIES["asft"].reference_model is True
    assert DFTStrategy.loss_reduction is LossReduction.TOKEN_MEAN
    assert ASFTStrategy.loss_reduction is LossReduction.SEQUENCE

    with pytest.raises(ValueError, match="label_smoothing"):
        DFTStrategy(model, "cpu", label_smoothing=0.1)
    with pytest.raises(ValueError, match="label_smoothing"):
        ASFTStrategy(model, "cpu", ref_model=ref, label_smoothing=0.1)
    with pytest.raises(ValueError, match="ref_model"):
        ASFTStrategy(model, "cpu", ref_model=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kl_coef"):
        ASFTStrategy(model, "cpu", ref_model=ref, kl_coef=-0.01)
    with pytest.raises(ValueError, match="kl_coef"):
        ASFTStrategy(model, "cpu", ref_model=ref, kl_coef=float("nan"))
    with pytest.raises(ValueError, match="kl_type"):
        ASFTStrategy(model, "cpu", ref_model=ref, kl_type="jsd")


@pytest.mark.parametrize("train_type", ["dft", "asft"])
def test_dataset_factory_and_cli_wire_dft_and_asft(tmp_path, monkeypatch, train_type):
    """DatasetFactory and train CLI build valid TrainConfig for dft and asft."""
    make_rollout_config(max_position_embeddings=16).to_file(tmp_path / "config.json")
    data_dir = tmp_path / "sft_bin"
    save_bin(
        str(data_dir),
        {
            "sequence": [torch.arange(1, 17)],
            "loss_mask": [torch.tensor([0, 0, 0, 0] + [1] * 12, dtype=torch.uint8)],
            "seq_lengths": [torch.tensor([8, 8], dtype=torch.int32)],
        },
        record_keys=["sequence", "loss_mask", "seq_lengths"],
    )

    ds = DatasetFactory.load(train_type, load_path=str(data_dir), window_size=16)
    assert len(ds) == 1
    assert "loss_mask" in ds[0]

    captured = []
    monkeypatch.setattr(
        train_module,
        "Trainer",
        lambda cfg, **_kw: (
            captured.append(cfg)
            or type("_Dummy", (), {"train": lambda self, **_k: None})()
        ),
    )

    args = [
        "--train_type",
        train_type,
        "--param_path",
        str(tmp_path),
        "--data_root_path",
        str(data_dir),
        "--window_size",
        "16",
        "--stride",
        "16",
        "--dp_mode",
        "none",
        "--loss_backend",
        "cuda_linear_ce",
        "--loss_chunk_size",
        "128",
    ]
    if train_type == "asft":
        args += ["--asft_kl_coef", "0.12", "--asft_kl_type", "reverse"]

    result = CliRunner().invoke(train_module.train_command, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(captured) == 1
    cfg = captured[0]
    assert cfg.strategy == train_type
    assert cfg.strategy_kwargs["loss_backend"] == "cuda_linear_ce"
    assert cfg.strategy_kwargs["loss_chunk_size"] == 128
    if train_type == "asft":
        assert cfg.strategy_kwargs["kl_coef"] == 0.12
        assert cfg.strategy_kwargs["kl_type"] == "reverse"
    else:
        assert "kl_coef" not in cfg.strategy_kwargs
        assert "kl_type" not in cfg.strategy_kwargs

    # Verify CP is rejected for ASFT but accepted for DFT config validation.
    cp_args = [
        "--train_type",
        train_type,
        "--param_path",
        str(tmp_path),
        "--data_root_path",
        str(data_dir),
        "--window_size",
        "16",
        "--stride",
        "16",
        "--dp_mode",
        "ddp",
        "--cp_size",
        "2",
        "--dry-run",
    ]
    cp_result = CliRunner().invoke(train_module.train_command, cp_args)
    if train_type == "asft":
        assert cp_result.exit_code != 0
    else:
        assert cp_result.exit_code == 0, (cp_result.output, cp_result.exception)


def test_asft_end_to_end_trainer_and_reference_checkpoint_resume(tmp_path):
    """End-to-end Trainer run with ASFT saves and restores frozen reference_model."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    mcfg = make_rollout_config(max_position_embeddings=16)
    mcfg.to_file(model_dir / "config.json")
    init_model = ModelFactory.create("autoregressive_lm", mcfg)
    init_sd = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
    from safetensors.torch import save_file

    save_file(init_sd, str(model_dir / "model.safetensors"))

    data_dir = tmp_path / "sft_data"
    seqs = [torch.randint(1, mcfg.backbone.vocab_size, (16,)) for _ in range(4)]
    masks = [torch.tensor([0, 0, 0, 0] + [1] * 12, dtype=torch.uint8) for _ in range(4)]
    lens = [torch.tensor([8, 8], dtype=torch.int32) for _ in range(4)]
    save_bin(
        str(data_dir),
        {"sequence": seqs, "loss_mask": masks, "seq_lengths": lens},
        record_keys=["sequence", "loss_mask", "seq_lengths"],
    )

    ckpt_dir = tmp_path / "ckpt_asft"
    cfg = TrainConfig(
        strategy="asft",
        strategy_kwargs={"kl_coef": 0.05, "kl_type": "forward", "loss_chunk_size": 4},
        model=ComponentSpec(type="autoregressive_lm"),
        dataset=ComponentSpec(
            type="packed",
            params={"path": str(data_dir), "train_type": "asft", "window_size": 16},
        ),
        optimizer=ComponentSpec(
            type="torch.optim:AdamW", params={"lr": 1e-3, "weight_decay": 0.0}
        ),
        scheduler=ComponentSpec(type="cosine", params={"min_rate": 0.1}),
        n_epoch=1,
        batch_per_device=2,
        grad_accum_steps=1,
        checkpoint=CheckpointConfig(ckpt_dir=str(ckpt_dir), ckpt_interval=1),
        metrics=["loss", "dft_loss", "kl_loss", "ce_loss", "dft_weight_mean"],
    )
    cfg.launcher.device_type = "cpu"
    cfg.launcher.backend = "gloo"

    Trainer(cfg).train(param_path=str(model_dir))
    step1_ckpt = ckpt_dir / "epoch_0_step_1"
    assert (step1_ckpt / "reference_model.pt").exists()

    # Resume from step 1 into a fresh checkpoint dir for epoch 2 and confirm
    # the restored reference stays pinned to init_sd (not re-anchored to step 1).
    ckpt_dir_resume = tmp_path / "ckpt_asft_resumed"
    cfg_resume = copy.deepcopy(cfg)
    cfg_resume.n_epoch = 2
    cfg_resume.checkpoint.ckpt_dir = str(ckpt_dir_resume)
    Trainer(cfg_resume).train(param_path=str(step1_ckpt), resume=True)

    step4_ckpts = sorted(ckpt_dir_resume.glob("epoch_*_step_4"))
    assert step4_ckpts, list(ckpt_dir_resume.iterdir())
    resumed_ref = torch.load(
        step4_ckpts[-1] / "reference_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    for key, val in init_sd.items():
        assert torch.allclose(resumed_ref[key].float(), val.float(), atol=1e-6), key


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("strategy_name", ["dft", "asft"])
def test_cuda_linear_ce_backend_matches_torch_on_gpu(strategy_name):
    """On CUDA, cuda_linear_ce (fused linear_logprobs / chunked KL) matches torch."""
    torch.manual_seed(99)
    model_t = _TinyLM(vocab=64, hidden=32).cuda()
    model_c = copy.deepcopy(model_t)
    ref = copy.deepcopy(model_t)
    ref.requires_grad_(False)
    with torch.no_grad():
        model_t.lm_head.weight.add_(0.2 * torch.randn_like(model_t.lm_head.weight))
        model_c.lm_head.weight.copy_(model_t.lm_head.weight)

    batch = {k: v.cuda() for k, v in _make_batch(vocab=64).items()}

    if strategy_name == "dft":
        s_t = DFTStrategy(model_t, "cuda", loss_backend="torch", loss_chunk_size=4)
        s_c = DFTStrategy(
            model_c, "cuda", loss_backend="cuda_linear_ce", loss_chunk_size=4
        )
    else:
        s_t = ASFTStrategy(
            model_t,
            "cuda",
            ref_model=ref,
            kl_coef=0.1,
            kl_type="forward",
            loss_backend="torch",
            loss_chunk_size=4,
        )
        s_c = ASFTStrategy(
            model_c,
            "cuda",
            ref_model=ref,
            kl_coef=0.1,
            kl_type="forward",
            loss_backend="cuda_linear_ce",
            loss_chunk_size=4,
        )

    out_t = s_t.compute_loss_output(batch)
    out_t["loss"].backward()
    out_c = s_c.compute_loss_output(batch)
    out_c["loss"].backward()

    assert math.isclose(
        out_t["loss"].item(), out_c["loss"].item(), rel_tol=1e-4, abs_tol=1e-5
    )
    for (name, pt), (_, pc) in zip(
        model_t.named_parameters(), model_c.named_parameters(), strict=True
    ):
        assert torch.allclose(pt.grad, pc.grad, rtol=1e-4, atol=1e-4), name


@pytest.mark.parametrize("kl_type", ["forward", "reverse"])
def test_asft_chunked_function_bias_and_no_grad_parity(kl_type):
    """Fused analytical ASFT head matches eager autograd with bias and under no_grad."""
    torch.manual_seed(77)
    model_t = _TinyLM(vocab=29, hidden=10, bias=True)
    model_c = copy.deepcopy(model_t)
    ref = copy.deepcopy(model_t)
    ref.requires_grad_(False)
    with torch.no_grad():
        model_t.lm_head.weight.add_(0.25 * torch.randn_like(model_t.lm_head.weight))
        model_t.lm_head.bias.add_(0.1 * torch.randn_like(model_t.lm_head.bias))
        model_c.load_state_dict(model_t.state_dict())

    batch = _make_batch(vocab=29)
    s_t = ASFTStrategy(
        model_t,
        "cpu",
        ref_model=ref,
        kl_coef=0.2,
        kl_type=kl_type,
        loss_backend="torch",
    )
    s_c = ASFTStrategy(
        model_c,
        "cpu",
        ref_model=ref,
        kl_coef=0.2,
        kl_type=kl_type,
        loss_backend="cuda_linear_ce",
        loss_chunk_size=3,
    )

    with torch.no_grad():
        eval_t = s_t.compute_loss_output(batch)
        eval_c = s_c.compute_loss_output(batch)
    assert math.isclose(
        eval_t["loss"].item(), eval_c["loss"].item(), rel_tol=1e-5, abs_tol=1e-6
    )

    out_t = s_t.compute_loss_output(batch)
    out_t["loss"].backward()
    out_c = s_c.compute_loss_output(batch)
    out_c["loss"].backward()
    assert math.isclose(
        out_t["loss"].item(), out_c["loss"].item(), rel_tol=1e-5, abs_tol=1e-6
    )
    for (name, pt), (_, pc) in zip(
        model_t.named_parameters(), model_c.named_parameters(), strict=True
    ):
        assert torch.allclose(pt.grad, pc.grad, rtol=1e-5, atol=1e-5), name


def test_linear_cross_entropy_head_loss_fn_runs_once():
    """LinearCrossEntropyHead delegates loss_fn with unsharded weight in a single call."""
    from astrai.model.components.linear import LinearCrossEntropyHead

    head = LinearCrossEntropyHead(8, 17, bias=True)
    x = torch.randn(5, 8, requires_grad=True)
    calls = []

    def _fn(inp, weight, bias):
        calls.append(
            (inp.shape, weight.shape, bias.shape if bias is not None else None)
        )
        return F.linear(inp, weight, bias).sum()

    out = head(x, loss_fn=_fn)
    out.backward()
    assert calls == [((5, 8), (17, 8), (17,))]
    assert x.grad is not None and head.weight.grad is not None
