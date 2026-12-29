"""One interface for local Hugging Face models and OpenAI-compatible APIs.

    llm = LLM(Config().executive)
    answers = llm.generate(["Question 1", "Question 2"])
"""
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from config import ModelConfig


@lru_cache(maxsize=None)
def _load(path: str):
    """Load each local model once, even if two roles share it."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype="auto", device_map="auto"
    )
    model.eval()
    return tokenizer, model


class LLM:
    def __init__(self, cfg: ModelConfig, model_path: str | None = None,
                 batch_size: int = 8, workers: int = 8):
        self.cfg = cfg
        self.path = model_path or cfg.name   # pass a checkpoint folder here
        self.batch_size = batch_size
        self.workers = workers
        self.client = None
        if cfg.api_base:
            from openai import OpenAI
            key = os.environ[cfg.api_key_env] if cfg.api_key_env else "EMPTY"
            self.client = OpenAI(base_url=cfg.api_base, api_key=key,
                                 max_retries=5)

    def generate(self, prompts: list[str], system: str | None = None,
                 temperature: float | None = None) -> list[str]:
        """Return one answer per prompt, in the same order."""
        temp = self.cfg.temperature if temperature is None else temperature
        chats = []
        for prompt in prompts:
            chat = [{"role": "system", "content": system}] if system else []
            chats.append(chat + [{"role": "user", "content": prompt}])

        if self.client:
            with ThreadPoolExecutor(self.workers) as pool:
                return list(pool.map(lambda c: self._api(c, temp), chats))

        answers = []
        for i in range(0, len(chats), self.batch_size):
            answers += self._local(chats[i:i + self.batch_size], temp)
        return answers

    def _api(self, chat: list[dict], temp: float) -> str:
        reply = self.client.chat.completions.create(
            model=self.path, messages=chat, temperature=temp,
            max_tokens=self.cfg.max_new_tokens,
        )
        return (reply.choices[0].message.content or "").strip()

    def _local(self, chats: list, temp: float) -> list[str]:
        import torch

        tokenizer, model = _load(self.path)
        inputs = tokenizer.apply_chat_template(
            chats, add_generation_prompt=True, padding=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)
        sampling = ({"do_sample": True, "temperature": temp} if temp > 0
                    else {"do_sample": False})
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=self.cfg.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id, **sampling,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [t.strip() for t in texts]