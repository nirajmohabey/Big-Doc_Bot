"""Load Hugging Face causal or seq2seq models for batched generation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
from configs.settings import get_settings
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)


@dataclass
class GeneratorModel:
    tokenizer: PreTrainedTokenizer
    model: PreTrainedModel
    is_causal: bool
    model_name_or_path: str


logger = logging.getLogger(__name__)


@torch.inference_mode()
def load_generator(model_path: str, local_files_only: bool = False) -> Optional[GeneratorModel]:
    if not model_path or not model_path.strip():
        return None
    path = model_path.strip()
    try:
        settings = get_settings()
        rev = settings.generator_revision if path == settings.generator_model else settings.generator_baseline_revision
        tok_kw = {"local_files_only": local_files_only, "trust_remote_code": False}
        if rev is not None:
            tok_kw["revision"] = rev
        tokenizer = AutoTokenizer.from_pretrained(path, **tok_kw)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        use_cuda = torch.cuda.is_available()
        device_map = "auto" if use_cuda else None
        dtype = torch.float16 if use_cuda else torch.float32
        arch = get_settings().generator_arch
        low = path.lower()
        if arch == "causal":
            use_causal = True
        elif arch == "seq2seq":
            use_causal = False
        else:
            use_causal = any(x in low for x in ("deepseek", "1.3b", "llama", "mistral", "gpt"))

        m_kw: dict = {
            "device_map": device_map,
            "trust_remote_code": False,
            "use_safetensors": True,
            "torch_dtype": dtype,
            "local_files_only": local_files_only,
        }
        if rev is not None:
            m_kw["revision"] = rev
        if use_causal:
            model = AutoModelForCausalLM.from_pretrained(path, **m_kw)
            is_causal = True
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(path, **m_kw)
            is_causal = False
        if device_map is None:
            model = model.to("cpu")
        model.eval()
        return GeneratorModel(
            tokenizer=tokenizer,
            model=model,
            is_causal=is_causal,
            model_name_or_path=path,
        )
    except Exception:
        logger.exception("Failed to load generator from %r", path)
        return None


def model_device(model: PreTrainedModel) -> torch.device:
    try:
        p = next(model.parameters())
        return p.device
    except StopIteration:
        return torch.device("cpu")
