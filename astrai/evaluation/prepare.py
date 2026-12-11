"""Stage 1 (prepare): chat prompt rendering, context checks, and sample expansion."""

from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class PreparedRequest:
    index: int
    sample_index: int
    item: Any
    prompt: str
    prefilled_think: bool


def format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool,
) -> str:
    """Render chat messages with an explicit ``enable_thinking`` flag."""
    try:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError as exc:
        raise ValueError(
            "Tokenizer apply_chat_template does not accept enable_thinking"
        ) from exc


def prepare_requests(
    items: Sequence[Any],
    tokenizer: Any,
    build_prompt: Callable[[Any, Any], str],
    gen_cfg: Any,
    *,
    validate_context: bool = False,
    on_prepare: Optional[Callable[[List[PreparedRequest]], None]] = None,
) -> List[PreparedRequest]:
    """Render prompts, optionally check context budget, and expand ``num_samples``."""
    requests: List[PreparedRequest] = []
    for index, item in enumerate(items):
        prompt = build_prompt(item, tokenizer)
        if validate_context:
            n_tok = len(tokenizer.encode(prompt))
            if n_tok + gen_cfg.max_tokens > gen_cfg.max_seq_len:
                raise ValueError(
                    f"Item {index} exceeds context budget "
                    f"({n_tok} + {gen_cfg.max_tokens} > {gen_cfg.max_seq_len})"
                )
        prefilled = prompt.rstrip().endswith("<think>")
        for s in range(gen_cfg.num_samples):
            requests.append(PreparedRequest(index, s, item, prompt, prefilled))
    if on_prepare is not None:
        on_prepare(requests)
    return requests
