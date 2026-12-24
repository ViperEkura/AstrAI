"""Three-axis causal edit evaluation: Efficacy, Generalization, and Locality."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.interpret.attribution import weight_sensitivity
from astrai.interpret.core import HookSession, LogitObjective, model_device
from astrai.interpret.edit import WeightEdit, patch_weights
from astrai.interpret.trace import trace_generation


@dataclass(frozen=True)
class EditEvalCase:
    """Prompt + logit objective evaluated before and after an edit."""

    input_ids: Tensor
    objective: LogitObjective
    label: str = ""


@dataclass
class CaseMetrics:
    """Pre/post-edit metrics on a single evaluation prompt."""

    label: str
    objective_before: float
    objective_after: float
    objective_delta: float
    prob_before: float
    prob_after: float
    rank_before: int
    rank_after: int
    kl_divergence: float
    top1_preserved: bool


@dataclass
class EditEvaluation:
    """Full Efficacy / Generalization / Locality report for a weight edit."""

    efficacy: CaseMetrics
    generalization: List[CaseMetrics] = field(default_factory=list)
    locality: List[CaseMetrics] = field(default_factory=list)
    mean_generalization_delta: float = 0.0
    mean_locality_kl: float = 0.0
    max_locality_kl: float = 0.0
    locality_top1_agreement: float = 1.0
    first_order_predicted_delta: Optional[float] = None
    gen_before: Optional[str] = None
    gen_after: Optional[str] = None
    first_diff_step: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format_report(self) -> str:
        eff = self.efficacy
        lines = [
            "=== Edit Evaluation ===",
            (
                f"Efficacy ({eff.label or 'target'}): "
                f"obj {eff.objective_before:+.3f} -> {eff.objective_after:+.3f} "
                f"(delta={eff.objective_delta:+.3f}), "
                f"p {eff.prob_before:.4f} -> {eff.prob_after:.4f}, "
                f"rank {eff.rank_before} -> {eff.rank_after}"
            ),
        ]
        if self.first_order_predicted_delta is not None:
            lines.append(
                f"First-order Taylor prediction: {self.first_order_predicted_delta:+.4f} "
                f"(actual: {eff.objective_delta:+.4f})"
            )
        if self.generalization:
            lines.append(
                f"Generalization ({len(self.generalization)} cases): "
                f"mean_delta={self.mean_generalization_delta:+.3f}"
            )
        if self.locality:
            lines.append(
                f"Locality ({len(self.locality)} cases): "
                f"mean_kl={self.mean_locality_kl:.6f}, "
                f"max_kl={self.max_locality_kl:.6f}, "
                f"top1_agreement={self.locality_top1_agreement:.1%}"
            )
        if self.gen_before is not None and self.gen_after is not None:
            lines.append(
                f"Generation diff (first_diff_step={self.first_diff_step}):\n"
                f"  before: {self.gen_before!r}\n"
                f"  after : {self.gen_after!r}"
            )
        return "\n".join(lines)


def _case_metrics(case: EditEvalCase, before: Tensor, after: Tensor) -> CaseMetrics:
    obj_b = float(case.objective.compute(before).item())
    obj_a = float(case.objective.compute(after).item())
    tid = case.objective.target_id
    kl = float(
        F.kl_div(
            F.log_softmax(after, dim=-1),
            F.log_softmax(before, dim=-1),
            reduction="sum",
            log_target=True,
        ).item()
    )
    return CaseMetrics(
        label=case.label,
        objective_before=obj_b,
        objective_after=obj_a,
        objective_delta=obj_a - obj_b,
        prob_before=float(torch.softmax(before, dim=-1)[tid].item()),
        prob_after=float(torch.softmax(after, dim=-1)[tid].item()),
        rank_before=int((before > before[tid]).sum().item()),
        rank_after=int((after > after[tid]).sum().item()),
        kl_divergence=max(kl, 0.0),
        top1_preserved=int(before.argmax().item()) == int(after.argmax().item()),
    )


def evaluate_edit(
    model: nn.Module,
    edit: Union[WeightEdit, Mapping[str, Tensor]],
    *,
    target_case: EditEvalCase,
    paraphrase_cases: Sequence[EditEvalCase] = (),
    locality_cases: Sequence[EditEvalCase] = (),
    compute_linearity: bool = False,
    max_new_tokens: int = 0,
    tokenizer: Any = None,
    eos_token_id: Optional[int] = None,
) -> EditEvaluation:
    """Measure Efficacy, Generalization, Locality (KL), and optional generation diff."""
    deltas = edit.deltas if isinstance(edit, WeightEdit) else edit
    all_cases = [target_case, *paraphrase_cases, *locality_cases]
    device = model_device(model)

    predicted_delta: Optional[float] = None
    if compute_linearity and deltas:
        names = set(deltas.keys())
        sens = weight_sensitivity(
            model,
            target_case.input_ids,
            target_case.objective,
            param_filter=lambda n: n in names,
            top_k_params=0,
            top_k_channels=0,
            return_grads=True,
        )
        predicted_delta = sum(
            float((sens.grads[n] * d.detach().float().cpu()).sum().item())
            for n, d in deltas.items()
            if n in sens.grads
        )

    def _eval_rows() -> List[Tensor]:
        rows: List[Tensor] = []
        for c in all_cases:
            sliced, _, pos = c.objective.slice_inputs(c.input_ids, device)
            rows.append(model(sliced)["logits"][0, pos].detach().float())
        return rows

    def _gen_ids() -> Optional[List[int]]:
        if max_new_tokens <= 0:
            return None
        return trace_generation(
            model,
            target_case.input_ids,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_token_id=eos_token_id,
            layers=(),
        ).generated_ids

    with HookSession(model):
        before_rows = _eval_rows()
        before_ids = _gen_ids()

    with patch_weights(model, deltas), HookSession(model):
        after_rows = _eval_rows()
        after_ids = _gen_ids()

    metrics = [
        _case_metrics(c, b, a) for c, b, a in zip(all_cases, before_rows, after_rows)
    ]
    n_para = len(paraphrase_cases)
    gen_m = metrics[1 : 1 + n_para]
    loc_m = metrics[1 + n_para :]

    gen_before: Optional[str] = None
    gen_after: Optional[str] = None
    first_diff: Optional[int] = None
    if before_ids is not None and after_ids is not None:
        first_diff = next(
            (i for i, (b, a) in enumerate(zip(before_ids, after_ids)) if b != a),
            min(len(before_ids), len(after_ids))
            if len(before_ids) != len(after_ids)
            else None,
        )
        gen_before = (
            tokenizer.decode(before_ids) if tokenizer is not None else str(before_ids)
        )
        gen_after = (
            tokenizer.decode(after_ids) if tokenizer is not None else str(after_ids)
        )

    return EditEvaluation(
        efficacy=metrics[0],
        generalization=gen_m,
        locality=loc_m,
        mean_generalization_delta=(
            sum(m.objective_delta for m in gen_m) / len(gen_m) if gen_m else 0.0
        ),
        mean_locality_kl=(
            sum(m.kl_divergence for m in loc_m) / len(loc_m) if loc_m else 0.0
        ),
        max_locality_kl=max((m.kl_divergence for m in loc_m), default=0.0),
        locality_top1_agreement=(
            sum(1.0 for m in loc_m if m.top1_preserved) / len(loc_m) if loc_m else 1.0
        ),
        first_order_predicted_delta=predicted_delta,
        gen_before=gen_before,
        gen_after=gen_after,
        first_diff_step=first_diff,
    )
