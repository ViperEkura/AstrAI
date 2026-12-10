"""Section rendering and loss-mask construction for preprocessing.

Provides two stateless entry points:

- :func:`render_batch`: tokenize a batch of raw JSONL records into single-output
  (pretrain / SFT) or multi-output (DPO / GRPO) dicts with loss masks.
- :func:`render_item`: single-record convenience wrapper over :func:`render_batch`.
"""

from typing import Dict, List, Optional, Tuple

from astrai.tokenize.chat_template import strip_history_thinking_messages


def _extract_domain(item: Dict, domain_key: Optional[str]) -> str:
    if not domain_key:
        return "__default__"
    val = item.get(domain_key, "__default__")
    return val if isinstance(val, str) else "__default__"


def _resolve_action(action: str, role: str, config) -> str:
    if action == "$role":
        return config.mask.get(role, config.mask_default)
    return action


def _check_ids(ids: List[int]) -> List[int]:
    if not isinstance(ids, list) or any(not isinstance(token, int) for token in ids):
        raise ValueError("tokenizer.encode must return a list of integer token IDs")
    return ids


def _plan_sections(
    item: Dict, sections: List, config, tokenizer, *, filter_text: bool
) -> List[Tuple[str, str, bool]]:
    plan: List[Tuple[str, str, bool]] = []
    first_section = True
    for sec in sections:
        field = sec["field"]
        action = sec["action"]
        if sec.get("template", False):
            messages = item.get(field)
            if not isinstance(messages, list) or not messages:
                continue
            if config.input.strip_history_thinking:
                messages = strip_history_thinking_messages(messages)
            enable_thinking = item.get("enable_thinking")
            if enable_thinking is None:
                enable_thinking = config.input.enable_thinking
            template_kwargs = {}
            if enable_thinking is not None:
                template_kwargs["enable_thinking"] = enable_thinking
            for msg in messages:
                rendered = tokenizer.apply_chat_template(
                    [msg],
                    tokenize=False,
                    add_generation_prompt=False,
                    **template_kwargs,
                )
                plan.append(
                    (
                        rendered,
                        _resolve_action(action, msg.get("role", ""), config),
                        False,
                    )
                )
        else:
            text = str(item.get(field, ""))
            if not text.strip():
                continue
            if filter_text:
                pp = config.preprocessing
                if len(text) < pp.min_chars or len(text) > pp.max_chars:
                    continue
            plan.append((text, action, sec.get("add_special_tokens", first_section)))
        first_section = False
    return plan


def _encode_plans(
    plans: List[List[Tuple[str, str, bool]]], tokenizer
) -> List[List[List[int]]]:
    encoded: List[List[List[int]]] = [[[] for _ in plan] for plan in plans]
    for add_special in (False, True):
        refs = [
            (item_idx, unit_idx, text)
            for item_idx, plan in enumerate(plans)
            for unit_idx, (text, _, add) in enumerate(plan)
            if add == add_special
        ]
        if not refs:
            continue
        ids_batch = tokenizer.encode(
            [text for _, _, text in refs], add_special_tokens=add_special
        )
        if not isinstance(ids_batch, list) or len(ids_batch) != len(refs):
            raise ValueError("tokenizer.encode batch must return one ID list per text")
        for (item_idx, unit_idx, _), ids in zip(refs, ids_batch, strict=True):
            encoded[item_idx][unit_idx] = _check_ids(ids)
    return encoded


def _assemble_sections(plan, encoded, config, tokenizer, *, prepend_bos: bool):
    all_ids: List[int] = []
    loss_mask: List[int] = []
    if prepend_bos and tokenizer.bos_token_id is not None:
        all_ids.append(tokenizer.bos_token_id)
        loss_mask.append(0)
    for (_, action, _), ids in zip(plan, encoded, strict=True):
        all_ids.extend(ids)
        loss_mask.extend([1 if action == "train" else 0] * len(ids))
    # Single-output samples stay intact until the shared overflow stage.
    # Preference/group outputs keep their independent length limits.
    if config.input.sources:
        max_len = config.preprocessing.max_seq_len
        start = -max_len if config.preprocessing.truncation_mode == "keep_end" else 0
        all_ids = all_ids[start : None if start else max_len]
        loss_mask = loss_mask[start : None if start else max_len]
    if not all_ids or (prepend_bos and len(all_ids) <= 1):
        return None, None
    return all_ids, loss_mask


def _render_sections_batch(
    items: List[Dict],
    sections: List,
    config,
    tokenizer,
    *,
    is_top_level: bool = False,
    filter_text: bool = True,
):
    has_template = any(s.get("template") for s in sections)
    filter_text = (
        filter_text
        and not has_template
        and all(s["action"] == "train" for s in sections)
    )
    plans = [
        _plan_sections(item, sections, config, tokenizer, filter_text=filter_text)
        for item in items
    ]
    encoded = _encode_plans(plans, tokenizer)
    return [
        _assemble_sections(
            plan, ids, config, tokenizer, prepend_bos=is_top_level and has_template
        )
        for plan, ids in zip(plans, encoded, strict=True)
    ]


def _render_list_field_batch(items: List[Dict], sections: List, config, tokenizer):
    per_item_ids: List[List[List[int]]] = [[] for _ in items]
    per_item_masks: List[List[List[int]]] = [[] for _ in items]

    for sec in sections:
        wrappers = []
        owners = []
        field = sec["field"]
        for item_idx, item in enumerate(items):
            values = item.get(field)
            if not isinstance(values, list):
                continue
            for val in values:
                if sec.get("template", False) and not isinstance(val, list):
                    continue
                wrappers.append({field: val if isinstance(val, list) else str(val)})
                owners.append(item_idx)

        section = {"add_special_tokens": False, **sec}
        rendered = _render_sections_batch(
            wrappers,
            [section],
            config,
            tokenizer,
            is_top_level=False,
            filter_text=False,
        )
        for owner, (ids, mask) in zip(owners, rendered, strict=True):
            if ids:
                per_item_ids[owner].append(ids)
                per_item_masks[owner].append(mask)

    return [
        (ids, masks) if ids else (None, None)
        for ids, masks in zip(per_item_ids, per_item_masks)
    ]


def _extract_raw_value(item: Dict, sections: List):
    raw = item.get(sections[0]["field"])
    if raw is None:
        return None
    if isinstance(raw, list):
        return [float(v) for v in raw]
    return [float(raw)]


def _assemble_single_outputs(items, rendered, config) -> List[Optional[Dict]]:
    results: List[Optional[Dict]] = []
    for item, (ids, mask) in zip(items, rendered, strict=True):
        if ids is None:
            results.append(None)
            continue
        result: Dict = {
            "sequence": ids,
            "domain": _extract_domain(item, config.output.domain_key),
        }
        if not all(m == 1 for m in mask):
            result["loss_mask"] = mask
        results.append(result)
    return results


def _render_chat_template_item(item: Dict, field: str, config, tokenizer):
    messages = item.get(field)
    if not isinstance(messages, list) or not messages:
        raise ValueError("Chat SFT requires a non-empty messages list")
    enable_thinking = item.get("enable_thinking")
    if enable_thinking is None:
        enable_thinking = config.input.enable_thinking
    template_kwargs = {
        "tools": item.get("tools") or [],
        "tokenize": True,
        "add_generation_prompt": False,
        "return_assistant_tokens_mask": True,
    }
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    if config.input.strip_history_thinking:
        template_kwargs["strip_history_thinking"] = True
    rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
    ids, mask = rendered["input_ids"], rendered["assistant_masks"]
    if not any(mask):
        raise ValueError(
            "Chat SFT has no supervised tokens; mark assistant output with generation blocks"
        )
    return ids, mask


def _render_single_batch(items: List[Dict], config, tokenizer) -> List[Optional[Dict]]:
    sections = config.input.sections
    if config.input.chat_template_mask:
        field = sections[0]["field"]
        rendered = [
            _render_chat_template_item(item, field, config, tokenizer) for item in items
        ]
        return _assemble_single_outputs(items, rendered, config)
    if not sections:
        return [None] * len(items)
    rendered = _render_sections_batch(
        items, sections, config, tokenizer, is_top_level=True
    )
    return _assemble_single_outputs(items, rendered, config)


def _render_multi_batch(items: List[Dict], config, tokenizer) -> List[Optional[Dict]]:
    sources_spec = getattr(config.input, "sources", None) or {}
    sources = {
        output_key: spec
        for output_key, spec in sources_spec.items()
        if spec.get("sections")
    }
    results: List[Dict] = [{} for _ in items]
    for output_key, spec in sources.items():
        sections = spec["sections"]
        if len(sections) == 1 and sections[0].get("action") == "value":
            rendered = [(_extract_raw_value(item, sections), None) for item in items]
        elif spec.get("list_field", False):
            rendered = _render_list_field_batch(items, sections, config, tokenizer)
        else:
            rendered = _render_sections_batch(
                items, sections, config, tokenizer, is_top_level=True
            )

        for result, (ids, mask) in zip(results, rendered, strict=True):
            if ids is None:
                continue
            result[output_key] = ids
            if mask is not None and (
                spec.get("list_field", False)
                or "mask_key" in spec
                or not all(m == 1 for m in mask)
            ):
                mask_key = spec.get("mask_key", f"{output_key}_mask")
                result[mask_key] = mask

    return [
        ({**result, "domain": _extract_domain(item, config.output.domain_key)})
        if sources and sources.keys() <= result.keys()
        else None
        for item, result in zip(items, results)
    ]


def render_batch(items: List[Dict], config, tokenizer) -> List[Optional[Dict]]:
    """Render a batch of raw records according to ``config.input``."""
    if getattr(config.input, "sources", None):
        return _render_multi_batch(items, config, tokenizer)
    return _render_single_batch(items, config, tokenizer)


def render_item(item: Dict, config, tokenizer) -> Optional[Dict]:
    """Render a single raw record."""
    return render_batch([item], config, tokenizer)[0]
