"""Per-token generation tracing, residual stream capture, Logit Lens, and exact DLA."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.interpret.core import (
    HookSession,
    RecordedActivations,
    ensure_batch_ids,
    final_rmsnorm_scale,
    model_device,
    project_to_logits,
    resolve_layer_indices,
)


@dataclass
class LayerContribution:
    """Per-layer Logit Lens and linearized Direct Logit Attribution summary."""

    layer: int
    attn_dla: float
    mlp_dla: float
    residual_logit: float
    residual_rank: int


@dataclass
class TokenStepTrace:
    """Captured diagnostics for one generated token step."""

    step: int
    position: int
    token_id: int
    token_text: str
    selected_logit: float
    selected_prob: float
    entropy: float
    topk_ids: List[int]
    topk_tokens: List[str]
    topk_logits: List[float]
    topk_probs: List[float]
    embed_dla: float = 0.0
    layers: List[LayerContribution] = field(default_factory=list)


@dataclass
class GenerationTrace:
    """Complete per-token trace across an autoregressive generation run."""

    prompt_ids: List[int]
    generated_ids: List[int]
    full_ids: List[int]
    steps: List[TokenStepTrace]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def format_summary(self, top_layers: int = 3) -> str:
        lines = [
            f"Prompt tokens: {len(self.prompt_ids)} | Generated tokens: {len(self.generated_ids)}"
        ]
        for s in self.steps:
            alts = ", ".join(
                f"{tok!r}:{prob:.2f}"
                for tok, prob in zip(s.topk_tokens[:3], s.topk_probs[:3])
            )
            layer_str = ""
            if s.layers:
                ranked = sorted(
                    s.layers,
                    key=lambda c: abs(c.attn_dla) + abs(c.mlp_dla),
                    reverse=True,
                )[:top_layers]
                layer_str = " | top DLA: " + ", ".join(
                    f"L{c.layer}(attn={c.attn_dla:+.2f},mlp={c.mlp_dla:+.2f},rank={c.residual_rank})"
                    for c in ranked
                )
            lines.append(
                f"[step {s.step:02d} pos {s.position:03d}] "
                f"id={s.token_id:<6d} tok={s.token_text!r:<12s} "
                f"p={s.selected_prob:.3f} H={s.entropy:.2f} top=[{alts}]{layer_str}"
            )
        return "\n".join(lines)


@dataclass
class ForwardCapture:
    """Activations, Logit Lens, and exact linearized DLA from a single forward pass."""

    logits: Tensor
    embed: Optional[Tensor]
    attn_outputs: Dict[int, Tensor]
    mlp_outputs: Dict[int, Tensor]
    layer_outputs: Dict[int, Tensor]
    mlp_keys: Dict[int, Tensor]
    embed_dla: Optional[Tensor] = None
    dla_attn: Dict[int, Tensor] = field(default_factory=dict)
    dla_mlp: Dict[int, Tensor] = field(default_factory=dict)
    logit_lens: Dict[int, Tensor] = field(default_factory=dict)


def _project_dla(
    model: nn.Module,
    delta_h: Tensor,
    rms_scale: Tensor,
    token_ids: Optional[Sequence[int]] = None,
) -> Tensor:
    scaled = delta_h.float().to(rms_scale.device) * rms_scale
    w = model.lm_head.weight
    if token_ids is not None:
        idx = torch.as_tensor(list(token_ids), dtype=torch.long, device=w.device)
        return F.linear(scaled, w.index_select(0, idx).float())
    return F.linear(scaled, w.float())


def _compute_dla_and_lens(
    model: nn.Module,
    rec: RecordedActivations,
    layer_indices: Sequence[int],
    last_layer: int,
    *,
    token_ids: Optional[Sequence[int]] = None,
    full_logit_lens: bool = False,
) -> Tuple[Optional[Tensor], Dict[int, Tensor], Dict[int, Tensor], Dict[int, Tensor]]:
    """Compute linearized DLA and Logit Lens shared by capture and generation tracing."""
    rms_scale = final_rmsnorm_scale(model, rec.block[last_layer])
    embed_dla = (
        _project_dla(model, rec.embed, rms_scale, token_ids=token_ids)
        if rec.embed is not None
        else None
    )
    lens_tokens = None if full_logit_lens else token_ids
    dla_attn = {
        i: _project_dla(model, rec.attn[i], rms_scale, token_ids=token_ids)
        for i in layer_indices
    }
    dla_mlp = {
        i: _project_dla(model, rec.mlp[i], rms_scale, token_ids=token_ids)
        for i in layer_indices
    }
    logit_lens = {
        i: project_to_logits(
            model, rec.block[i], apply_norm=True, token_ids=lens_tokens
        )
        for i in layer_indices
    }
    return embed_dla, dla_attn, dla_mlp, logit_lens


def capture_forward(
    model: nn.Module,
    input_ids: Tensor,
    *,
    layers: Optional[Sequence[int]] = None,
    positions: Optional[Sequence[int]] = None,
    target_ids: Optional[Sequence[int]] = None,
    compute_logit_lens: bool = True,
    record_mlp_keys: bool = False,
    expert: Optional[str] = None,
    to_cpu: bool = False,
) -> ForwardCapture:
    """Run one teacher-forcing forward pass and capture residual stream + exact DLA."""
    ids = ensure_batch_ids(input_ids, model_device(model))
    seq_len = ids.shape[1]
    pos_list = (
        [p if p >= 0 else seq_len + p for p in positions]
        if positions is not None
        else None
    )
    resolved = resolve_layer_indices(model, layers)
    last_layer = resolve_layer_indices(model, None)[-1]
    rec_layers = (
        sorted(set(resolved) | {last_layer}) if compute_logit_lens else resolved
    )

    with HookSession(model) as session:
        rec = session.record(
            rec_layers,
            positions=pos_list,
            embed=True,
            attn=True,
            mlp=True,
            block=True,
            mlp_keys=record_mlp_keys,
            expert=expert,
        )
        logits = model(ids)["logits"]
        if pos_list is not None:
            idx = torch.as_tensor(pos_list, dtype=torch.long, device=logits.device)
            logits = logits.index_select(1, idx)

        embed_dla: Optional[Tensor] = None
        dla_attn: Dict[int, Tensor] = {}
        dla_mlp: Dict[int, Tensor] = {}
        logit_lens: Dict[int, Tensor] = {}
        if compute_logit_lens:
            embed_dla, dla_attn, dla_mlp, logit_lens = _compute_dla_and_lens(
                model, rec, resolved, last_layer, token_ids=target_ids
            )

    move = lambda t: t.cpu() if to_cpu else t
    move_dict = lambda d: {k: move(v) for k, v in d.items()}
    return ForwardCapture(
        logits=move(logits),
        embed=move(rec.embed) if rec.embed is not None else None,
        attn_outputs=move_dict({i: rec.attn[i] for i in resolved}),
        mlp_outputs=move_dict({i: rec.mlp[i] for i in resolved}),
        layer_outputs=move_dict({i: rec.block[i] for i in resolved}),
        mlp_keys=move_dict(rec.mlp_keys),
        embed_dla=move(embed_dla) if embed_dla is not None else None,
        dla_attn=move_dict(dla_attn),
        dla_mlp=move_dict(dla_mlp),
        logit_lens=move_dict(logit_lens),
    )


def _decode_token(tokenizer: Any, token_id: int) -> str:
    if tokenizer is None:
        return f"<{token_id}>"
    try:
        return tokenizer.decode([token_id], skip_special_tokens=False)
    except TypeError:
        return tokenizer.decode([token_id])


def _sample_next_token(
    logits_1d: Tensor,
    *,
    temperature: float,
    top_k: int,
    generator: Optional[torch.Generator],
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d).item())
    scaled = logits_1d.float() / temperature
    if 0 < top_k < scaled.shape[-1]:
        vals, idx = torch.topk(scaled, k=top_k)
        choice = int(
            torch.multinomial(
                torch.softmax(vals, dim=-1), 1, generator=generator
            ).item()
        )
        return int(idx[choice].item())
    return int(
        torch.multinomial(torch.softmax(scaled, dim=-1), 1, generator=generator).item()
    )


def trace_generation(
    model: nn.Module,
    input_ids: Tensor,
    *,
    tokenizer: Any = None,
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    top_k: int = 5,
    eos_token_id: Optional[int] = None,
    layers: Optional[Sequence[int]] = None,
    contrast_id: Optional[int] = None,
    seed: Optional[int] = None,
) -> GenerationTrace:
    """Autoregressively generate tokens and trace per-step logits, Logit Lens, and DLA."""
    device = model_device(model)
    seq = ensure_batch_ids(input_ids, device)
    prompt_list = seq[0].tolist()
    generated: List[int] = []
    steps: List[TokenStepTrace] = []

    resolved = resolve_layer_indices(model, layers)
    last_layer = resolve_layer_indices(model, None)[-1]
    rec_layers = sorted(set(resolved) | {last_layer})
    gen = torch.Generator(device=device).manual_seed(seed) if seed is not None else None

    for step_idx in range(max_new_tokens):
        pos = seq.shape[1] - 1
        with HookSession(model) as session:
            rec = (
                session.record(
                    rec_layers,
                    positions=[pos],
                    embed=True,
                    attn=True,
                    mlp=True,
                    block=True,
                )
                if resolved
                else None
            )
            step_logits = model(seq)["logits"][0, pos].float()
            probs = torch.softmax(step_logits, dim=-1)
            entropy = float(
                -(probs * torch.log_softmax(step_logits, dim=-1)).sum().item()
            )
            next_id = _sample_next_token(
                step_logits, temperature=temperature, top_k=top_k, generator=gen
            )
            k = min(max(top_k, 1), step_logits.shape[-1])
            top_vals, top_idx = torch.topk(step_logits, k=k)
            top_probs = probs.index_select(0, top_idx)

            embed_score = 0.0
            layer_contribs: List[LayerContribution] = []
            if rec is not None:
                track_ids = (
                    [next_id, contrast_id] if contrast_id is not None else [next_id]
                )
                emb_d, attn_d, mlp_d, lens = _compute_dla_and_lens(
                    model,
                    rec,
                    resolved,
                    last_layer,
                    token_ids=track_ids,
                    full_logit_lens=True,
                )

                def _margin(t: Tensor) -> float:
                    return float(
                        (t[0, 0, 0] - t[0, 0, 1]).item()
                        if contrast_id is not None
                        else t[0, 0, 0].item()
                    )

                embed_score = _margin(emb_d) if emb_d is not None else 0.0
                for lid in resolved:
                    full_row = lens[lid][0, 0]
                    target_val = full_row[next_id]
                    rank = int((full_row > target_val).sum().item())
                    res_val = float(
                        (target_val - full_row[contrast_id]).item()
                        if contrast_id is not None
                        else target_val.item()
                    )
                    layer_contribs.append(
                        LayerContribution(
                            layer=lid,
                            attn_dla=_margin(attn_d[lid]),
                            mlp_dla=_margin(mlp_d[lid]),
                            residual_logit=res_val,
                            residual_rank=rank,
                        )
                    )

        steps.append(
            TokenStepTrace(
                step=step_idx,
                position=pos,
                token_id=next_id,
                token_text=_decode_token(tokenizer, next_id),
                selected_logit=float(step_logits[next_id].item()),
                selected_prob=float(probs[next_id].item()),
                entropy=entropy,
                topk_ids=top_idx.tolist(),
                topk_tokens=[
                    _decode_token(tokenizer, int(t)) for t in top_idx.tolist()
                ],
                topk_logits=[float(v) for v in top_vals.tolist()],
                topk_probs=[float(v) for v in top_probs.tolist()],
                embed_dla=embed_score,
                layers=layer_contribs,
            )
        )
        generated.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break
        seq = torch.cat(
            [seq, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
        )

    return GenerationTrace(
        prompt_ids=prompt_list,
        generated_ids=generated,
        full_ids=prompt_list + generated,
        steps=steps,
    )
