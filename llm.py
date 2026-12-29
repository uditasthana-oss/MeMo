"""Unified LLM interface for local Hugging Face models and OpenAI-compatible APIs.

Supports:
  - Local HF models on CPU, single CUDA GPU, or MPS (explicit device & dtype)
  - Hosted OpenAI-compatible APIs (OpenAI, OpenRouter, Together, Groq, vLLM, etc.)
  - Robust JSON extraction and thinking-tag stripping
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

from config import ModelConfig, resolve_api_key


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(dtype_name: str, device: str):
    import torch
    if dtype_name == "auto":
        if device.startswith("cuda"):
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Use one of {sorted(mapping)} or 'auto'.")
    return mapping[dtype_name]


@lru_cache(maxsize=None)
def _load_local(path: str, device_cfg: str, dtype_cfg: str, trust_remote_code: bool):
    """Load each local model once per (path, device, dtype) tuple."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _resolve_device(device_cfg)
    dtype = _resolve_dtype(dtype_cfg, device)

    tokenizer = AutoTokenizer.from_pretrained(
        path, padding_side="left", trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Transformers v5 prefers `dtype=`; older v4 releases expect `torch_dtype=`.
    load_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **load_kwargs)

    model.to(device)
    model.eval()
    return tokenizer, model, device


def strip_thinking_and_fences(text: str) -> str:
    """Remove <think>...</think> blocks and outer markdown code fences."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_value(reply: str, expected_type: type | tuple[type, ...] | None = None) -> Any:
    """Extract the first valid JSON value (optionally matching expected_type) from text."""
    cleaned = strip_thinking_and_fences(reply)
    if not cleaned:
        return None
    # Fast path: whole reply is valid JSON
    try:
        val = json.loads(cleaned)
        if expected_type is None or isinstance(val, expected_type):
            return val
    except json.JSONDecodeError:
        pass
    # Scan for embedded JSON objects/arrays
    decoder = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                val, _ = decoder.raw_decode(cleaned, i)
            except json.JSONDecodeError:
                continue
            if expected_type is None or isinstance(val, expected_type):
                return val
    return None


def is_idk(text: str) -> bool:
    """Detect abstention responses ('I don't know', empty, etc.)."""
    t = (text or "").strip().lower()
    if not t:
        return True
    markers = (
        "i don't know",
        "i do not know",
        "cannot answer",
        "not enough information",
        "insufficient information",
    )
    return any(m in t for m in markers)


class LLM:
    """Uniform text generation wrapper for both local HF and OpenAI-compatible APIs."""

    def __init__(
        self,
        cfg: ModelConfig,
        model_path: str | None = None,
        batch_size: int | None = None,
        workers: int | None = None,
    ):
        self.cfg = cfg
        self.path = model_path or cfg.name
        if not self.path:
            raise ValueError("ModelConfig.name (or model_path) must be non-empty.")
        self.batch_size = batch_size if batch_size is not None else cfg.batch_size
        self.workers = workers if workers is not None else cfg.workers
        self.client = None
        if cfg.api_base:
            from openai import OpenAI
            key = resolve_api_key(cfg.api_key_env)
            self.client = OpenAI(
                base_url=cfg.api_base,
                api_key=key,
                timeout=cfg.timeout,
                max_retries=cfg.max_retries,
            )

    def generate(
        self,
        prompts: list[str],
        system: str | None = None,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        """Return one response string per prompt, preserving order."""
        if not prompts:
            return []
        temp = self.cfg.temperature if temperature is None else temperature
        max_tok = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        chats = []
        for prompt in prompts:
            chat = [{"role": "system", "content": system}] if system else []
            chat.append({"role": "user", "content": prompt})
            chats.append(chat)

        if self.client is not None:
            if len(chats) == 1 or self.workers <= 1:
                return [self._api(c, temp, max_tok) for c in chats]
            with ThreadPoolExecutor(max_workers=min(self.workers, len(chats))) as pool:
                return list(pool.map(lambda c: self._api(c, temp, max_tok), chats))

        answers: list[str] = []
        for i in range(0, len(chats), max(1, self.batch_size)):
            answers.extend(self._local(chats[i:i + max(1, self.batch_size)], temp, max_tok))
        return answers

    def _api(self, chat: list[dict[str, str]], temp: float, max_tok: int) -> str:
        kwargs: dict[str, Any] = {
            "model": self.path,
            "messages": chat,
            "temperature": temp,
            "top_p": self.cfg.top_p,
            "max_tokens": max_tok,
        }
        if self.cfg.extra_body:
            kwargs["extra_body"] = self.cfg.extra_body

        last_err: Exception | None = None
        for attempt in range(max(1, self.cfg.max_retries)):
            try:
                reply = self.client.chat.completions.create(**kwargs)
                return (reply.choices[0].message.content or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.cfg.max_retries:
                    time.sleep(min(2.0 ** attempt, 16.0))
        raise RuntimeError(f"API call to '{self.path}' failed after {self.cfg.max_retries} attempts: {last_err}") from last_err

    def _local(self, chats: list[list[dict[str, str]]], temp: float, max_tok: int) -> list[str]:
        import torch

        tokenizer, model, device = _load_local(
            self.path, self.cfg.device, self.cfg.dtype, self.cfg.trust_remote_code
        )
        if getattr(tokenizer, "chat_template", None):
            texts = [
                tokenizer.apply_chat_template(
                    c, tokenize=False, add_generation_prompt=True
                )
                for c in chats
            ]
        else:
            # Fallback for tokenizers without a chat template (e.g., tiny test models).
            texts = [
                "\n".join(f"{m['role'].upper()}: {m['content']}" for m in c) + "\nASSISTANT: "
                for c in chats
            ]

        inputs = tokenizer(texts, padding=True, return_tensors="pt").to(device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tok,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temp and temp > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = self.cfg.top_p
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output = model.generate(**inputs, **gen_kwargs)

        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [t.strip() for t in decoded]
