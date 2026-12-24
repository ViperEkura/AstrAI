"""CLI tool for per-token generation tracing, attribution, and weight editing."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import click
import torch

from astrai.interpret import (
    EditEvalCase,
    EditorFactory,
    KeySpace,
    LogitObjective,
    attribution_patching,
    evaluate_edit,
    knowledge_neurons,
    resolve_decoder_layers,
    trace_generation,
    weight_sensitivity,
)
from astrai.logging import setup_logging
from astrai.model import AutoModel
from astrai.tokenize import AutoTokenizer
from astrai.torch_utils import resolve_dtype


def _common_options(fn: Callable) -> Callable:
    for opt in reversed(
        [
            click.option("--param_path", type=click.Path(exists=True), required=True),
            click.option("--prompt", type=str, required=True),
            click.option("--contrast_token", type=str, default=None),
            click.option("--device", type=str, default="auto", show_default=True),
            click.option("--dtype", type=str, default="bfloat16", show_default=True),
        ]
    ):
        fn = opt(fn)
    return fn


def _target_options(fn: Callable) -> Callable:
    for opt in reversed(
        [
            click.option("--target_token", type=str, required=True),
            click.option("--step", type=int, default=-1, show_default=True),
            click.option("--expert", type=str, default=None),
        ]
    ):
        fn = opt(fn)
    return fn


def _load_model_and_tokenizer(
    param_path: str, device: str, dtype: str
) -> Tuple[torch.nn.Module, AutoTokenizer]:
    resolved_dev = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    model = (
        AutoModel.from_pretrained(param_path)
        .to(device=resolved_dev, dtype=resolve_dtype(dtype))
        .eval()
    )
    return model, AutoTokenizer.from_pretrained(param_path)


def _encode(tokenizer: AutoTokenizer, text: str) -> torch.Tensor:
    ids = tokenizer.encode(text)
    if not ids:
        raise click.ClickException(f"Text {text!r} encoded to zero tokens")
    return torch.tensor([ids], dtype=torch.long)


def _token_id(tokenizer: AutoTokenizer, spec: str) -> int:
    return (
        int(spec[3:])
        if spec.startswith("id:")
        else int(_encode(tokenizer, spec)[0, 0].item())
    )


def _parse_layers(raw: Optional[str]) -> Optional[List[int]]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()] if raw else None


def _read_lines(path: Optional[str]) -> List[str]:
    if not path:
        return []
    return [
        line.strip()
        for line in Path(path).read_text("utf-8").splitlines()
        if line.strip()
    ]


def _build_objective(
    tokenizer: AutoTokenizer, target: str, contrast: Optional[str], step: int
) -> LogitObjective:
    cid = _token_id(tokenizer, contrast) if contrast is not None else None
    return LogitObjective(
        target_id=_token_id(tokenizer, target),
        step=step,
        contrast_id=cid,
        kind="margin" if cid is not None else "logit",
    )


@click.group(help="AstrAI mechanistic interpretability and targeted weight editing.")
def cli() -> None:
    pass


@cli.command(help="Trace per-token generation with Logit Lens and exact DLA.")
@_common_options
@click.option("--max_new_tokens", type=int, default=16, show_default=True)
@click.option("--temperature", type=float, default=0.0, show_default=True)
@click.option("--top_k", type=int, default=5, show_default=True)
@click.option("--layers", type=str, default=None)
@click.option("--output", type=click.Path(), default=None)
def trace(
    param_path: str,
    prompt: str,
    contrast_token: Optional[str],
    device: str,
    dtype: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    layers: Optional[str],
    output: Optional[str],
) -> None:
    model, tok = _load_model_and_tokenizer(param_path, device, dtype)
    res = trace_generation(
        model,
        _encode(tok, prompt),
        tokenizer=tok,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=getattr(tok, "eos_token_id", None),
        layers=_parse_layers(layers),
        contrast_id=_token_id(tok, contrast_token) if contrast_token else None,
    )
    click.echo(res.format_summary())
    if output:
        res.save_json(output)


@cli.command(help="Locate sensitive weights or causal SwiGLU neurons.")
@_common_options
@_target_options
@click.option(
    "--method",
    type=click.Choice(["sensitivity", "atp", "kn"]),
    default="sensitivity",
    show_default=True,
)
@click.option("--corrupt_prompt", type=str, default=None)
@click.option("--layers", type=str, default=None)
@click.option("--top_k", type=int, default=16, show_default=True)
@click.option("--ig_steps", type=int, default=16, show_default=True)
@click.option("--output", type=click.Path(), default=None)
def locate(
    param_path: str,
    prompt: str,
    contrast_token: Optional[str],
    device: str,
    dtype: str,
    target_token: str,
    step: int,
    expert: Optional[str],
    method: str,
    corrupt_prompt: Optional[str],
    layers: Optional[str],
    top_k: int,
    ig_steps: int,
    output: Optional[str],
) -> None:
    model, tok = _load_model_and_tokenizer(param_path, device, dtype)
    ids = _encode(tok, prompt)
    obj = _build_objective(tok, target_token, contrast_token, step)
    parsed_layers = _parse_layers(layers)

    if method == "sensitivity":
        rep = weight_sensitivity(
            model, ids, obj, top_k_params=top_k, top_k_channels=min(8, top_k)
        )
        click.echo(f"Objective ({obj.kind}): {rep.objective_value:+.4f}")
        for p in rep.parameters:
            ch = ",".join(str(i) for i, _ in p.top_in_channels[:4])
            click.echo(
                f"  {p.name:<48s} grad={p.grad_norm:.4e} taylor={p.taylor_score:.4e}"
                + (f" top_in=[{ch}]" if ch else "")
            )
        payload = {
            "method": method,
            "objective_value": rep.objective_value,
            "parameters": [asdict(p) for p in rep.parameters],
        }
    elif method == "atp":
        if corrupt_prompt is None:
            raise click.ClickException("method=atp requires --corrupt_prompt")
        rep = attribution_patching(
            model,
            ids,
            _encode(tok, corrupt_prompt),
            obj,
            layers=parsed_layers,
            include_mlp_neurons=True,
            top_k_neurons=top_k,
            expert=expert,
        )
        click.echo(f"AtP clean={rep.clean_score:+.4f} corrupt={rep.corrupt_score:+.4f}")
        for c in rep.components[:top_k]:
            click.echo(
                f"  L{c.layer:02d}.{c.component:<4s} score={c.score:+.4f} pos={c.pos_score:+.4f}"
            )
        for n in rep.neurons[:top_k]:
            click.echo(
                f"  neuron L{n.layer:02d}[{n.neuron}] score={n.score:+.4f} act={n.activation:+.4f}"
            )
        payload = {"method": method, **asdict(rep)}
    else:
        n_layers = len(resolve_decoder_layers(model))
        target_layers = parsed_layers or list(range(max(0, n_layers // 2), n_layers))
        neurons = knowledge_neurons(
            model,
            ids,
            obj,
            layers=target_layers,
            steps=ig_steps,
            top_k=top_k,
            expert=expert,
        )
        for n in neurons:
            click.echo(
                f"  neuron L{n.layer:02d}[{n.neuron:<5d}] ig={n.score:+.5f} act={n.activation:+.4f}"
            )
        payload = {"method": method, "neurons": [asdict(n) for n in neurons]}

    if output:
        Path(output).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), "utf-8"
        )


@cli.command(help="Apply a registered weight editor and run three-axis evaluation.")
@_common_options
@_target_options
@click.option(
    "--method",
    type=click.Choice(["neuron", "rank1", "rome", "alphaedit"]),
    default="alphaedit",
    show_default=True,
)
@click.option("--layers", type=str, required=True)
@click.option(
    "--neuron_mode",
    type=click.Choice(["suppress", "amplify", "steer"]),
    default="steer",
    show_default=True,
)
@click.option("--top_k_neurons", type=int, default=8, show_default=True)
@click.option("--scale", type=float, default=0.0, show_default=True)
@click.option("--alpha", type=float, default=0.2, show_default=True)
@click.option("--v_lr", type=float, default=0.1, show_default=True)
@click.option("--v_steps", type=int, default=25, show_default=True)
@click.option("--ridge", type=float, default=1e-2, show_default=True)
@click.option("--null_threshold", type=float, default=1e-2, show_default=True)
@click.option("--bg_file", type=click.Path(exists=True), default=None)
@click.option("--paraphrase_file", type=click.Path(exists=True), default=None)
@click.option("--max_new_tokens", type=int, default=12, show_default=True)
@click.option("--save_dir", type=click.Path(), default=None)
def edit(**kwargs) -> None:
    model, tok = _load_model_and_tokenizer(
        kwargs["param_path"], kwargs["device"], kwargs["dtype"]
    )
    ids = _encode(tok, kwargs["prompt"])
    obj = _build_objective(
        tok, kwargs["target_token"], kwargs["contrast_token"], kwargs["step"]
    )
    target_layers = _parse_layers(kwargs["layers"]) or []
    bg_tensors = [_encode(tok, p) for p in _read_lines(kwargs["bg_file"])]
    method = kwargs["method"]

    key_spaces = (
        KeySpace.from_batches(
            model,
            bg_tensors,
            layers=target_layers,
            threshold=kwargs["null_threshold"],
            expert=kwargs["expert"],
        )
        if (bg_tensors and method in ("rome", "alphaedit"))
        else None
    )
    editor = EditorFactory.create_from_config(
        method, {**kwargs, "layers": target_layers, "key_spaces": key_spaces}
    )
    weight_edit = editor.compute(model, ids, obj)

    para_cases = [
        EditEvalCase(
            input_ids=_encode(tok, p),
            objective=LogitObjective(
                target_id=obj.target_id, contrast_id=obj.contrast_id, kind=obj.kind
            ),
            label=f"paraphrase_{i}",
        )
        for i, p in enumerate(_read_lines(kwargs["paraphrase_file"]))
    ]
    loc_cases = [
        EditEvalCase(
            input_ids=t,
            objective=LogitObjective(target_id=obj.target_id, kind="logit"),
            label=f"locality_{i}",
        )
        for i, t in enumerate(bg_tensors)
    ]
    ev = evaluate_edit(
        model,
        weight_edit,
        target_case=EditEvalCase(input_ids=ids, objective=obj, label="target"),
        paraphrase_cases=para_cases,
        locality_cases=loc_cases,
        compute_linearity=True,
        max_new_tokens=kwargs["max_new_tokens"],
        tokenizer=tok,
        eos_token_id=getattr(tok, "eos_token_id", None),
    )
    click.echo(f"Method: {weight_edit.method} | delta norms: {weight_edit.norms()}")
    click.echo(ev.format_report())
    if kwargs["save_dir"]:
        saved = weight_edit.save(
            model, kwargs["save_dir"], src_path=kwargs["param_path"]
        )
        click.echo(f"Exported edited checkpoint to {saved}")


if __name__ == "__main__":
    setup_logging()
    cli()
