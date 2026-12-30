"""RAG-style batched generation: dynamic batching, grounded citations, OOM fallback."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from configs.settings import Settings, get_settings
from llm.json_strict import (
    safe_json_extract_object,
    validate_citations,
    validate_insight_payload,
)
from llm.model_loader import GeneratorModel, model_device

logger = logging.getLogger(__name__)


@dataclass
class StructuredCodeInsight:
    summary: str
    docstring: str
    issues: str
    cited_chunk_ids: list[str]
    parsed: bool = True  # False when the reply was not valid JSON and is shown as plain text


_JSON_INSTRUCTION = """You are a senior software engineer. Given RETRIEVED CONTEXT from the same repository and TARGET SOURCE, respond with ONLY a compact JSON object (no markdown fences) using exactly these keys:
{"summary": "<one paragraph>", "docstring": "<suggested docstring or JSDoc-style block>", "issues": "<bullet-style text of potential bugs or risks, or empty string>", "cited_chunk_ids": ["<chunk_id>", ...]}
Rules for cited_chunk_ids: include only chunk_id values that appear in the RETRIEVED CONTEXT headers (chunk_id=...). If there is no retrieved context, use an empty array []. Do not invent ids."""


def _build_prompt(
    context: str,
    target_code: str,
    is_causal: bool,
    extra_suffix: str = "",
) -> str:
    ctx = context.strip() or "(no additional context retrieved)"
    code = target_code.strip()
    if is_causal:
        base = (
            f"{_JSON_INSTRUCTION}\n\n### Retrieved context\n{ctx}\n\n### Target code\n{code}\n\n### JSON\n"
        )
    else:
        base = (
            f"{_JSON_INSTRUCTION}\n\nRetrieved context:\n{ctx}\n\nTarget code:\n{code}\n\nJSON:"
        )
    return base + extra_suffix


def _longest_prefix(text: str, fits) -> str:
    """Return the longest prefix that fits. Decoding tokens instead would drop line breaks in T5."""
    if fits(text):
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if fits(text[:middle]):
            low = middle
        else:
            high = middle - 1
    return text[:low]


def _fit_prompt(
    tokenizer: PreTrainedTokenizer,
    context: str,
    target_code: str,
    is_causal: bool,
    extra_suffix: str,
    max_tokens: int,
) -> str:
    """Build a prompt within the token limit that always holds the target and the instructions.

    The target gets at least three quarters of the space that the instructions leave.
    The context gets the rest, one whole chunk at a time, so each visible id has its code.
    """

    def tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True))

    def build(ctx: str, code: str) -> str:
        return _build_prompt(ctx, code, is_causal, extra_suffix)

    prompt = build(context, target_code)
    if tokens(prompt) <= max_tokens:
        return prompt

    room = max(0, max_tokens - tokens(build("", "")))
    context_share = min(room // 4, tokens(context)) if context.strip() else 0
    code = _longest_prefix(target_code.strip(), lambda part: tokens(part) <= room - context_share)
    code = _longest_prefix(code, lambda part: tokens(build("", part)) <= max_tokens)

    kept = ""
    for number, chunk in enumerate(re.split(r"\n(?=--- chunk_id=)", context.strip())):
        longer = f"{kept}\n{chunk}" if kept else chunk
        if tokens(build(longer, code)) > max_tokens:
            if number == 0:
                kept = _longest_prefix(chunk, lambda part: tokens(build(part, code)) <= max_tokens)
                if "\n" not in kept:  # Only a cut header is left, with no code under it.
                    kept = ""
            break
        kept = longer
    return build(kept, code)


def _visible_ids(prompt: str, allowed: set[str]) -> set[str]:
    return {chunk_id for chunk_id in allowed if f"chunk_id={chunk_id} |" in prompt}


def _decode_insight(raw: str, allowed_chunk_ids: set[str]) -> StructuredCodeInsight:
    d = safe_json_extract_object(raw)
    validate_insight_payload(d)
    cited = [str(x) for x in d["cited_chunk_ids"]]
    validate_citations(cited, allowed_chunk_ids)
    return StructuredCodeInsight(
        summary=str(d["summary"]).strip(),
        docstring=str(d["docstring"]).strip(),
        issues=str(d["issues"]).strip(),
        cited_chunk_ids=cited,
    )


def _decode_insight_fallback(raw: str, allowed_chunk_ids: set[str]) -> StructuredCodeInsight:
    try:
        return _decode_insight(raw, allowed_chunk_ids)
    except Exception:
        logger.warning("insight_json_parse_failed; using raw text fallback with sanitized citations")
        try:
            d = safe_json_extract_object(raw)
            validate_insight_payload(d)
            cited = [str(x) for x in d["cited_chunk_ids"] if str(x) in allowed_chunk_ids]
        except Exception:
            cited = []
        return StructuredCodeInsight(
            summary=raw[:2000].strip(),
            docstring="",
            issues="",
            cited_chunk_ids=cited,
            parsed=False,
        )


def _is_oom_error(e: BaseException) -> bool:
    msg = str(e).lower()
    if "out of memory" in msg:
        return True
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    return False


def _prompt_token_lens(tokenizer: PreTrainedTokenizer, prompts: list[str], max_length: int) -> list[int]:
    return [
        len(tokenizer.encode(p, add_special_tokens=True, truncation=True, max_length=max_length))
        for p in prompts
    ]


def _batch_fits(idxs: list[int], lens: list[int], max_tb: int, max_bs: int) -> bool:
    if len(idxs) > max_bs:
        return False
    mx = max(lens[i] for i in idxs)
    # Conservative padding bound: worst case batch pads to max seq len per row.
    return mx * len(idxs) <= max_tb


def _pack_into_batches(
    lens: list[int],
    global_indices: list[int],
    max_tb: int,
    max_bs: int,
) -> list[list[int]]:
    """Greedy bin-packing: global_indices index into the prompts list for this sub-call."""
    ordered = sorted(global_indices, key=lambda i: lens[i], reverse=True)
    batches: list[list[int]] = []
    for i in ordered:
        placed = False
        for bi in range(len(batches)):
            cand = batches[bi] + [i]
            if _batch_fits(cand, lens, max_tb, max_bs):
                batches[bi] = cand
                placed = True
                break
        if not placed:
            batches.append([i])
    return batches


def _run_one_forward(
    gen: GeneratorModel,
    batch: list[str],
    max_new_tokens: int,
) -> list[str]:
    tokenizer = gen.tokenizer
    model: PreTrainedModel = gen.model
    device = model_device(model)
    device_type = "cuda" if device.type == "cuda" else "cpu"
    enc = tokenizer(
        batch,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=get_settings().generation_max_input_tokens,
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.inference_mode(), torch.amp.autocast(device_type=device_type, enabled=device_type == "cuda"):
        if gen.is_causal:
            ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        else:
            ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

    decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
    out_texts: list[str] = []
    for text, prompt in zip(decoded, batch):
        if gen.is_causal and text.startswith(prompt):
            text = text[len(prompt) :].strip()
        out_texts.append(text)
    return out_texts


def _generate_with_oom_halving(
    gen: GeneratorModel,
    batch: list[str],
    max_new_tokens: int,
    settings: Settings,
) -> list[str]:
    if not batch:
        return []
    try:
        return _run_one_forward(gen, batch, max_new_tokens)
    except RuntimeError as e:
        if (
            settings.generation_oom_retry_halving
            and len(batch) > 1
            and torch.cuda.is_available()
            and _is_oom_error(e)
        ):
            torch.cuda.empty_cache()
            mid = len(batch) // 2
            logger.warning("generation_oom_halving batch %s -> %s + %s", len(batch), mid, len(batch) - mid)
            a = _generate_with_oom_halving(gen, batch[:mid], max_new_tokens, settings)
            b = _generate_with_oom_halving(gen, batch[mid:], max_new_tokens, settings)
            return a + b
        raise


def _batch_generate_dynamic(
    gen: GeneratorModel,
    prompts: list[str],
    max_new_tokens: int,
    settings: Settings,
) -> list[str]:
    if not prompts:
        return []
    tokenizer = gen.tokenizer
    max_bs = max(1, settings.generation_batch_size)

    if not settings.generation_dynamic_batching:
        out: list[str] = []
        for i in range(0, len(prompts), max_bs):
            chunk = prompts[i : i + max_bs]
            out.extend(_generate_with_oom_halving(gen, chunk, max_new_tokens, settings))
        return out

    lens = _prompt_token_lens(tokenizer, prompts, settings.generation_max_input_tokens)
    max_tb = max(512, settings.generation_max_prompt_tokens_per_batch)
    global_idx = list(range(len(prompts)))
    batches = _pack_into_batches(lens, global_idx, max_tb, max_bs)

    out = [""] * len(prompts)
    for bind in batches:
        sub = [prompts[i] for i in bind]
        texts = _generate_with_oom_halving(gen, sub, max_new_tokens, settings)
        for j, gi in enumerate(bind):
            out[gi] = texts[j]
    return out


def generate_structured_insight_batch(
    gen: GeneratorModel,
    items: list[tuple[str, str, set[str]]],
) -> list[StructuredCodeInsight]:
    settings = get_settings()
    max_tok = settings.max_new_tokens
    max_attempts = max(settings.generation_json_retries, settings.citation_json_retries)

    n = len(items)

    def fit(ctx: str, code: str, suffix: str = "") -> str:
        return _fit_prompt(
            gen.tokenizer, ctx, code, gen.is_causal, suffix, settings.generation_max_input_tokens
        )

    prompts = [fit(ctx, code) for ctx, code, _ in items]
    results: list[StructuredCodeInsight | None] = [None] * n
    raws = [""] * n
    # The model may cite only the chunks it can see.
    allowed_sets = [_visible_ids(prompts[i], items[i][2]) for i in range(n)]

    strict_json = (
        "\n\nOutput ONLY one JSON object with keys summary, docstring, issues (strings), "
        "cited_chunk_ids (array of strings). No prose.\n"
    )

    for attempt in range(max_attempts):
        active = [i for i in range(n) if results[i] is None]
        if not active:
            break
        sub_prompts = [prompts[i] for i in active]
        sub_raws = _batch_generate_dynamic(gen, sub_prompts, max_tok, settings)
        failed: list[int] = []
        for j, i in enumerate(active):
            raws[i] = sub_raws[j]
            try:
                results[i] = _decode_insight(raws[i], allowed_sets[i])
            except Exception as e:
                failed.append(i)
                logger.debug("insight_attempt_fail i=%s err=%s", i, e)
        if not failed:
            break
        for i in failed:
            ctx, code, _ = items[i]
            aid = sorted(allowed_sets[i])[:24]
            cite_hint = (
                f"\nValid cited_chunk_ids MUST be chosen only from this exact set "
                f"(copy ids verbatim; use [] if empty): {aid!r}\n"
            )
            prompts[i] = fit(ctx, code, strict_json + cite_hint)
            allowed_sets[i] = _visible_ids(prompts[i], allowed_sets[i])
        logger.info("insight_retry attempt=%s failed_indices=%s", attempt + 1, failed)

    out: list[StructuredCodeInsight] = []
    for i in range(n):
        if results[i] is not None:
            out.append(results[i])
        else:
            out.append(_decode_insight_fallback(raws[i], allowed_sets[i]))
    return out


def generate_structured_insight(
    gen: GeneratorModel,
    retrieved_context: str,
    target_code: str,
    allowed_chunk_ids: set[str] | None = None,
) -> StructuredCodeInsight:
    allowed = allowed_chunk_ids if allowed_chunk_ids is not None else set()
    return generate_structured_insight_batch(gen, [(retrieved_context, target_code, allowed)])[0]
