"""Unit tests for astrai.interpret tracing, attribution, editing, and evaluation."""

from typing import List

import pytest
import torch
from click.testing import CliRunner

from astrai.interpret import (
    EditEvalCase,
    EditorFactory,
    KeySpace,
    LogitObjective,
    activation_patching,
    attribution_patching,
    capture_forward,
    evaluate_edit,
    knowledge_neurons,
    patch_weights,
    resolve_mlp_down,
    save_edited_checkpoint,
    trace_generation,
    weight_sensitivity,
)
from astrai.model.automodel import AutoModel
from astrai.model.autoregressive_lm import AutoRegressiveLM
from scripts.tools import interpret as interpret_cli
from tests.support.models import make_tiny_config


class _DummyTokenizer:
    eos_token_id = 0

    def encode(self, text: str) -> List[int]:
        return [(ord(ch) % 40) + 1 for ch in text]

    def decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"t{t}" for t in tokens)


def _make_dense_lm(
    seed: int = 7,
    *,
    num_layers: int = 3,
    hidden_size: int = 32,
    intermediate_size: int = 48,
    vocab_size: int = 64,
    tie_word_embeddings: bool = False,
) -> AutoRegressiveLM:
    torch.manual_seed(seed)
    cfg = make_tiny_config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
    )
    return AutoRegressiveLM(cfg).eval()


def _make_moe_lm(seed: int = 13) -> AutoRegressiveLM:
    torch.manual_seed(seed)
    cfg = make_tiny_config(
        vocab_size=64,
        hidden_size=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=32,
        num_hidden_layers=2,
        max_position_embeddings=64,
        ffn_type="moe",
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
    )
    return AutoRegressiveLM(cfg).eval()


def test_capture_forward_residual_and_dla_parity():
    model = _make_dense_lm()
    ids = torch.tensor([[3, 7, 11, 5, 9]], dtype=torch.long)

    cap = capture_forward(model, ids, record_mlp_keys=True)
    with torch.no_grad():
        direct_logits = model(ids)["logits"].float()

    assert torch.allclose(cap.logits.float(), direct_logits, atol=1e-5)

    reconstructed = cap.embed_dla.clone()
    for layer_idx in range(3):
        reconstructed = reconstructed + cap.dla_attn[layer_idx] + cap.dla_mlp[layer_idx]
        assert cap.mlp_keys[layer_idx].shape == (1, 5, 48)
    if model.lm_head.bias is not None:
        reconstructed = reconstructed + model.lm_head.bias.float()

    assert torch.allclose(reconstructed, direct_logits, atol=1e-4)
    assert torch.allclose(cap.logit_lens[2], direct_logits, atol=1e-4)


def test_trace_generation_greedy_matches_direct_forward(tmp_path):
    model = _make_dense_lm(seed=19)
    prompt = torch.tensor([[4, 8, 12]], dtype=torch.long)

    trace = trace_generation(
        model,
        prompt,
        tokenizer=_DummyTokenizer(),
        max_new_tokens=5,
        temperature=0.0,
        top_k=4,
    )

    seq = prompt.clone()
    expected: List[int] = []
    with torch.no_grad():
        for _ in range(5):
            nxt = int(torch.argmax(model(seq)["logits"][0, -1]).item())
            expected.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)

    assert trace.generated_ids == expected
    assert all(
        len(s.layers) == 3 and s.layers[-1].residual_rank == 0 for s in trace.steps
    )
    assert "Prompt tokens: 3" in trace.format_summary()
    out_json = tmp_path / "trace.json"
    trace.save_json(out_json)
    assert out_json.is_file()


def test_weight_sensitivity_matches_finite_difference():
    model = _make_dense_lm(seed=23)
    ids = torch.tensor([[2, 6, 14, 21]], dtype=torch.long)
    obj = LogitObjective(target_id=5, contrast_id=9, step=-1, kind="margin")
    for p in model.parameters():
        p.requires_grad_(False)

    report = weight_sensitivity(
        model,
        ids,
        obj,
        param_filter=lambda n: n == "model.layers.1.mlp.down.weight",
        top_k_params=5,
        top_k_channels=6,
        return_grads=True,
    )
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert len(report.parameters) == 1
    assert len(report.parameters[0].top_in_channels) == 6

    grad = report.grads["model.layers.1.mlp.down.weight"]
    delta = 1e-4 * (grad / grad.norm().clamp(min=1e-12))
    predicted = float((grad * delta).sum().item())

    with torch.no_grad():
        before = float(obj.compute(model(ids)["logits"]).item())
    with (
        patch_weights(model, {"model.layers.1.mlp.down.weight": delta}),
        torch.no_grad(),
    ):
        after = float(obj.compute(model(ids)["logits"]).item())

    assert (after - before) == pytest.approx(predicted, rel=2e-2, abs=1e-5)


def test_attribution_patching_knowledge_neurons_and_exact_patching():
    model = _make_dense_lm(seed=31)
    clean_ids = torch.tensor([[3, 10, 15, 22]], dtype=torch.long)
    corrupt_ids = torch.tensor([[3, 25, 15, 22]], dtype=torch.long)
    obj = LogitObjective(target_id=12, contrast_id=4, step=-1, kind="margin")

    atp = attribution_patching(
        model, clean_ids, corrupt_ids, obj, include_mlp_neurons=True, top_k_neurons=8
    )
    assert len(atp.components) == 6
    assert len(atp.neurons) == 8
    assert any(abs(c.score) > 0.0 for c in atp.components)

    kn = knowledge_neurons(model, clean_ids, obj, layers=[1, 2], steps=8, top_k=6)
    assert len(kn) == 6 and any(abs(n.score) > 0.0 for n in kn)

    exact = activation_patching(
        model, clean_ids, corrupt_ids, obj, targets=[(0, "block"), (2, "block")]
    )
    assert exact.components[-1].pos_score == pytest.approx(exact.clean_score, abs=1e-5)
    assert exact.components[-1].recovery == pytest.approx(1.0, abs=1e-4)


def test_patch_weights_bit_exact_restore_bf16():
    model = _make_dense_lm(seed=41).to(dtype=torch.bfloat16)
    target_name = "model.layers.1.mlp.down.weight"
    orig_bytes = model.get_parameter(target_name).detach().clone()
    delta = torch.full_like(orig_bytes, 0.375)

    with pytest.raises(RuntimeError, match="forced failure"):
        with patch_weights(model, {target_name: delta}):
            assert not torch.equal(model.get_parameter(target_name), orig_bytes)
            raise RuntimeError("forced failure")

    assert torch.equal(model.get_parameter(target_name), orig_bytes)


def test_neuron_editor_suppress_and_steer():
    model = _make_dense_lm(seed=47)
    ids = torch.tensor([[5, 9, 13, 17]], dtype=torch.long)
    obj = LogitObjective(target_id=8, contrast_id=2, step=-1, kind="margin")

    sup = EditorFactory.create(
        "neuron", layers=[2], neuron_mode="suppress", top_k_neurons=4, scale=0.0
    ).compute(model, ids, obj)
    assert sup.method == "neuron:suppress" and any(
        v > 0.0 for v in sup.norms().values()
    )

    steered = EditorFactory.create(
        "neuron", layers=[2], neuron_mode="steer", top_k_neurons=4, alpha=0.5
    ).compute(model, ids, obj)
    with torch.no_grad():
        base_logits = model(ids)["logits"]
    with steered.patch(model), torch.no_grad():
        new_logits = model(ids)["logits"]
    assert not torch.allclose(base_logits, new_logits)


def test_rank1_rome_and_alphaedit_nullspace():
    model = _make_dense_lm(seed=53, num_layers=3, hidden_size=24, intermediate_size=64)
    target_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    bg_batches = [
        torch.tensor([[10, 11, 12, 13]], dtype=torch.long),
        torch.tensor([[20, 21, 22, 23]], dtype=torch.long),
        torch.tensor([[30, 31, 32, 33]], dtype=torch.long),
    ]
    obj = LogitObjective(target_id=18, contrast_id=7, step=-1, kind="margin")

    spaces = KeySpace.from_batches(model, bg_batches, layers=[1], threshold=1e-4)
    assert 0 < spaces[1].null_dim < spaces[1].dim

    alpha_edit = EditorFactory.create(
        "alphaedit", layers=[1], key_spaces=spaces, v_lr=0.15, v_steps=30, ridge=1e-3
    ).compute(model, target_ids, obj)
    assert alpha_edit.method == "alphaedit"

    bg_keys = [
        capture_forward(
            model, b, layers=[1], compute_logit_lens=False, record_mlp_keys=True
        )
        .mlp_keys[1]
        .reshape(-1, 64)
        for b in bg_batches
    ]
    k0 = torch.cat(bg_keys, dim=0).float()
    w_orig = model.model.layers[1].mlp.down.weight.detach().float()
    delta_w = alpha_edit.deltas["model.layers.1.mlp.down.weight"].float()
    rel_bg_err = (k0 @ delta_w.T).norm() / (k0 @ w_orig.T).norm().clamp(min=1e-12)
    assert float(rel_bg_err.item()) < 1e-4

    loc_cases = [
        EditEvalCase(
            input_ids=b,
            objective=LogitObjective(target_id=18, step=-1, kind="logit"),
            label=f"bg_{i}",
        )
        for i, b in enumerate(bg_batches)
    ]
    alpha_eval = evaluate_edit(
        model,
        alpha_edit,
        target_case=EditEvalCase(input_ids=target_ids, objective=obj, label="target"),
        locality_cases=loc_cases,
        compute_linearity=True,
        max_new_tokens=3,
    )
    assert alpha_eval.efficacy.objective_delta > 0.5
    assert alpha_eval.max_locality_kl < 1e-5
    assert alpha_eval.locality_top1_agreement == 1.0
    assert (
        alpha_eval.gen_before is not None and "Efficacy" in alpha_eval.format_report()
    )

    spaces_multi = KeySpace.from_batches(model, bg_batches, layers=[1, 2])
    rome_edit = EditorFactory.create(
        "rome", layers=[1, 2], key_spaces=spaces_multi, v_lr=0.15, v_steps=25
    ).compute(model, target_ids, obj)
    assert rome_edit.method == "rome" and len(rome_edit.deltas) == 2
    rome_eval = evaluate_edit(
        model,
        rome_edit,
        target_case=EditEvalCase(input_ids=target_ids, objective=obj),
        locality_cases=loc_cases,
    )
    assert rome_eval.efficacy.objective_delta > 0.5


def test_gradient_editor_moe_and_checkpoint_export(tmp_path):
    moe = _make_moe_lm()
    with pytest.raises(ValueError, match="explicit expert selector"):
        resolve_mlp_down(moe.model.layers[0])
    assert (
        resolve_mlp_down(moe.model.layers[0], expert="shared:0")
        is moe.model.layers[0].mlp.shared_experts[0].down
    )
    assert (
        resolve_mlp_down(moe.model.layers[0], expert="routed:2")
        is moe.model.layers[0].mlp.routed_experts[2].down
    )

    ids = torch.tensor([[2, 4, 6, 8]], dtype=torch.long)
    obj = LogitObjective(target_id=10, step=-1, kind="log_prob")
    grad_edit = EditorFactory.create(
        "grad",
        param_names=["model.layers.0.mlp.shared_experts.0.down.weight"],
        lr=1e-2,
        rank=2,
    ).compute(moe, ids, obj)
    delta = grad_edit.deltas["model.layers.0.mlp.shared_experts.0.down.weight"].float()
    assert (
        grad_edit.method == "grad" and int(torch.linalg.matrix_rank(delta).item()) <= 2
    )

    # Non-destructive save + tied-embedding round-trip.
    tied = _make_dense_lm(seed=61, tie_word_embeddings=True)
    orig_w = tied.model.layers[1].mlp.down.weight.detach().clone()
    edit_res = EditorFactory.create(
        "neuron", neurons=[(1, 0)], neuron_mode="steer", alpha=0.1
    ).compute(tied, ids, LogitObjective(target_id=3, contrast_id=4, kind="margin"))
    export_dir = edit_res.save(tied, tmp_path / "edited_ckpt")
    assert torch.equal(tied.model.layers[1].mlp.down.weight, orig_w)

    edit_res.apply(tied)
    reloaded = AutoModel.from_pretrained(str(export_dir)).eval()
    with torch.no_grad():
        assert torch.allclose(tied(ids)["logits"], reloaded(ids)["logits"], atol=1e-5)


def test_interpret_cli_smoke(tmp_path, monkeypatch):
    model = _make_dense_lm(seed=71)
    ckpt_dir = save_edited_checkpoint(model, tmp_path / "tiny_ckpt")
    monkeypatch.setattr(
        interpret_cli,
        "_load_model_and_tokenizer",
        lambda _path, _dev, _dtype: (model, _DummyTokenizer()),
    )

    runner = CliRunner()
    res_trace = runner.invoke(
        interpret_cli.cli,
        [
            "trace",
            "--param_path",
            str(ckpt_dir),
            "--prompt",
            "hello",
            "--max_new_tokens",
            "3",
        ],
    )
    assert res_trace.exit_code == 0, res_trace.output
    assert "Prompt tokens: 5" in res_trace.output

    res_loc = runner.invoke(
        interpret_cli.cli,
        [
            "locate",
            "--param_path",
            str(ckpt_dir),
            "--prompt",
            "hello",
            "--target_token",
            "id:5",
            "--contrast_token",
            "id:8",
            "--method",
            "sensitivity",
            "--top_k",
            "4",
        ],
    )
    assert res_loc.exit_code == 0, res_loc.output
    assert "Objective (margin)" in res_loc.output

    res_edit = runner.invoke(
        interpret_cli.cli,
        [
            "edit",
            "--param_path",
            str(ckpt_dir),
            "--prompt",
            "hello",
            "--target_token",
            "id:5",
            "--contrast_token",
            "id:8",
            "--method",
            "rome",
            "--layers",
            "1",
            "--v_steps",
            "5",
            "--max_new_tokens",
            "2",
        ],
    )
    assert res_edit.exit_code == 0, res_edit.output
    assert "Edit Evaluation" in res_edit.output
